//! Device memory: buffer allocation and `Buffer`.
use crate::*;
use ash::{vk, Device};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Memory type for `flags`, preferring one without unrequested DEVICE_LOCAL / HOST_VISIBLE bits:
/// with ReBAR (or on APUs) the first type that merely *contains* HOST_VISIBLE can be
/// DEVICE_LOCAL VRAM, which would put "spill to system RAM" buffers (GTT KV cache, offloaded MoE
/// experts, staging) back into VRAM, and plain device buffers should not use up the BAR window.
pub(crate) unsafe fn find_mem_type(mp: &vk::PhysicalDeviceMemoryProperties, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
    let avoid = (vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE) & !flags;
    let ok = |i: u32| (type_bits & (1 << i)) != 0 && mp.memory_types[i as usize].property_flags.contains(flags);
    (0..mp.memory_type_count)
        .find(|&i| ok(i) && !mp.memory_types[i as usize].property_flags.intersects(avoid))
        .or_else(|| (0..mp.memory_type_count).find(|&i| ok(i)))
}

pub(crate) unsafe fn alloc_raw_buffer(
    dev: &Device,
    mp: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    flags: vk::MemoryPropertyFlags,
    families: &[u32],
) -> Result<(vk::Buffer, vk::DeviceMemory), VkError> {
    // 16 bytes of tail padding: shaders read packed bytes as 32-bit words and may touch the word
    // after the last byte they use (e.g. `bytes4` in dequant_i8.glsl at the end of a tensor).
    // Descriptors bind WHOLE_SIZE, so the padding is in range.
    // Buffers the copy queue may touch are shared by both queue families (no ownership transfers).
    let ci = vk::BufferCreateInfo::default().size(size.saturating_add(16)).usage(usage);
    let ci = if families.len() >= 2 {
        ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families)
    } else {
        ci.sharing_mode(vk::SharingMode::EXCLUSIVE)
    };
    let buf = dev.create_buffer(&ci, None)?;
    let req = dev.get_buffer_memory_requirements(buf);
    let Some(mem_type) = find_mem_type(mp, req.memory_type_bits, flags) else {
        dev.destroy_buffer(buf, None);
        return Err(VkError::NoMemoryType);
    };
    // Out-of-memory here is routine (VRAM -> GTT fallback), so release the buffer on failure.
    let mem = match dev.allocate_memory(
        &vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type),
        None,
    ) {
        Ok(m) => m,
        Err(e) => {
            dev.destroy_buffer(buf, None);
            return Err(e.into());
        }
    };
    if let Err(e) = dev.bind_buffer_memory(buf, mem, 0) {
        dev.destroy_buffer(buf, None);
        dev.free_memory(mem, None);
        return Err(e.into());
    }
    Ok((buf, mem))
}

pub struct Buffer {
    pub(crate) ctx: Arc<VkContext>,
    pub(crate) buf: vk::Buffer,
    pub(crate) mem: vk::DeviceMemory,
    pub(crate) size: u64,
    pub(crate) mapped: bool,
}

impl Buffer {
    pub fn size(&self) -> u64 {
        self.size
    }
}

/// See `VkContext::create_shared_buffer`. Whoever uses `bytes` / `bytes_mut` makes sure the GPU is not writing (or, for
/// `bytes_mut`, using) that memory at the time.
pub struct SharedBuffer {
    pub buf: Arc<Buffer>,
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
}

// SAFETY: the mapping lives as long as `buf` and is plain memory; access is coordinated by the callers.
unsafe impl Send for SharedBuffer {}
unsafe impl Sync for SharedBuffer {}

impl SharedBuffer {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: mapped for `len` bytes while `buf` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// The 32-bit word at `off`, read afresh (the GPU may be writing it).
    pub fn word(&self, off: usize) -> u32 {
        assert!(off + 4 <= self.len && off.is_multiple_of(4));
        // SAFETY: in range and aligned; AtomicU32 has u32's layout.
        unsafe { &*(self.ptr.add(off) as *const std::sync::atomic::AtomicU32) }.load(Ordering::Acquire)
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` keeps other CPU users out.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // An `upload_async` copy into this buffer may still be in flight (e.g. a model load that
        // failed part-way): wait for it before the memory is freed.
        if self.ctx.async_pending.load(Ordering::Acquire) {
            let mut exec = self.ctx.exec.lock().unwrap_or_else(|e| e.into_inner());
            self.ctx.drain_async(&mut exec);
        }
        self.ctx.frees.fetch_add(1, Ordering::Release);
        unsafe {
            if self.mapped {
                self.ctx.device.unmap_memory(self.mem);
            }
            self.ctx.device.destroy_buffer(self.buf, None);
            self.ctx.device.free_memory(self.mem, None);
        }
    }
}
