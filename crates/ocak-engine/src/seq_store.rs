//! Sequences of the linear-state Vulkan executors with position-indexed KV (Nemotron-H, NemoChonk): the working one,
//! those of the multi-slot decode, and the ones parked in host memory. Each owns its recurrent states (a conv history
//! and a state matrix per recurrent layer) and one KV buffer per attention layer.

use std::sync::Arc;

use ocak_vk::{Buffer, VkContext};

use crate::exec::{EngineError, SlotStep};

pub(crate) const PAGE_TOKENS: usize = 16;

/// First KV capacity of a slot; it doubles as needed.
const SLOT_CAP0: usize = 4096;

fn be(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(e.to_string())
}

/// Buffers of one sequence. Empty (`cap` 0) when a slot took the working ones.
#[derive(Default)]
pub(crate) struct SeqSet {
    pub conv: Vec<Buffer>,
    pub state: Vec<Buffer>,
    pub kv: Vec<Buffer>,
    /// Tokens the KV holds room for.
    pub cap: usize,
}

impl SeqSet {
    pub fn states(&self) -> impl Iterator<Item = &Buffer> + Clone {
        self.conv.iter().chain(&self.state)
    }
}

/// A sequence in host memory: its recurrent states and the KV pages of its first `len` tokens, back to back.
struct Parked {
    data: Vec<u8>,
    len: usize,
}

/// One row of a multi-sequence step.
pub(crate) struct RowSeq {
    slot: usize,
    pos: usize,
}

impl RowSeq {
    pub fn of(s: &SlotStep<'_>) -> Self {
        Self {
            slot: s.rec_slot,
            pos: s.pos,
        }
    }
}

/// Buffer sizes of a sequence.
pub(crate) struct SeqShape {
    /// Recurrent layers, with the bytes of each one's conv history and state.
    pub n_rec: usize,
    pub conv_bytes: u64,
    pub state_bytes: u64,
    /// Bytes per KV page of every attention layer.
    pub kv_page_bytes: Vec<u64>,
    pub max_ctx: usize,
}

pub(crate) struct SeqStore {
    ctx: Arc<VkContext>,
    shape: SeqShape,
    /// The working sequence: room for `max_ctx` tokens, or less while slots are in use.
    pub work: SeqSet,
    /// Sequences of the multi-slot decode; `slot_save` swaps one with the working set.
    slots: Vec<Option<SeqSet>>,
    /// Buffers of a finished slot, larger than the working ones: the next sequence takes them.
    spare: Option<SeqSet>,
    parked: Vec<Option<Parked>>,
    /// Memory of a dropped parked sequence, for the next one (touching new pages takes about as long as the copy).
    park_buf: Vec<u8>,
}

impl SeqStore {
    pub fn new(ctx: Arc<VkContext>, shape: SeqShape) -> Result<Self, EngineError> {
        let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(64)).map_err(be);
        let (mut conv, mut state) = (Vec::new(), Vec::new());
        for _ in 0..shape.n_rec {
            conv.push(mk(shape.conv_bytes)?);
            state.push(mk(shape.state_bytes)?);
        }
        let pages = shape.max_ctx.div_ceil(PAGE_TOKENS) as u64;
        let kv = shape.kv_page_bytes.iter().map(|b| mk(pages * b)).collect::<Result<_, _>>()?;
        let cap = shape.max_ctx;
        Ok(Self {
            ctx,
            shape,
            work: SeqSet { conv, state, kv, cap },
            slots: Vec::new(),
            spare: None,
            parked: Vec::new(),
            park_buf: Vec::new(),
        })
    }

    /// Buffers for one more sequence with KV for `cap` tokens. The states are read and written by every token and must
    /// fit in VRAM; the KV may go to host memory.
    fn new_seq(&self, cap: usize) -> Result<SeqSet, EngineError> {
        let (conv, state, n) = (self.shape.conv_bytes.max(64), self.shape.state_bytes.max(64), self.shape.n_rec);
        if !crate::qwen4_vk::vram_fits(&self.ctx, (conv + state) * n as u64) {
            return Err(EngineError::SlotsBusy);
        }
        let mk =
            |bytes: u64| -> Result<Vec<Buffer>, EngineError> { (0..n).map(|_| self.ctx.create_device_buffer(bytes).map_err(be)).collect() };
        Ok(SeqSet {
            conv: mk(conv)?,
            state: mk(state)?,
            kv: self.new_kv(cap)?,
            cap,
        })
    }

    fn new_kv(&self, cap: usize) -> Result<Vec<Buffer>, EngineError> {
        let pages = cap.div_ceil(PAGE_TOKENS) as u64;
        let sizes = self.shape.kv_page_bytes.iter().map(|b| (pages * b).max(64));
        let vram = crate::qwen4_vk::vram_fits(&self.ctx, sizes.clone().sum());
        if !vram {
            eprintln!("ocak: VRAM full: a {cap}-token KV cache goes to host memory");
        }
        sizes
            .map(|n| {
                if vram {
                    self.ctx.create_device_buffer(n).or_else(|_| self.ctx.create_gtt_buffer(n))
                } else {
                    self.ctx.create_gtt_buffer(n)
                }
                .map_err(be)
            })
            .collect()
    }

    /// `kv` with room for `cap` tokens and the same contents (pages lie in position order).
    fn grown_kv(&self, kv: &[Buffer], cap: usize) -> Result<Vec<Buffer>, EngineError> {
        let new = self.new_kv(cap)?;
        let mut rec = self.ctx.try_begin().map_err(be)?;
        for (a, b) in kv.iter().zip(&new) {
            rec.copy_buf_region(a, 0, b, 0, a.size().min(b.size()));
        }
        rec.finish_and_wait().map_err(be)?;
        Ok(new)
    }

    fn cap_for(&self, need: usize) -> usize {
        need.next_power_of_two().max(SLOT_CAP0).min(self.shape.max_ctx)
    }

    /// Room for `need` tokens in the working caches.
    pub fn ensure_cap(&mut self, need: usize) -> Result<(), EngineError> {
        if need > self.work.cap && self.work.cap < self.shape.max_ctx {
            let cap = self.cap_for(need);
            self.work.kv = self.grown_kv(&self.work.kv, cap)?;
            self.work.cap = cap;
        }
        Ok(())
    }

    /// Working buffers for a new sequence: a finished slot's when they are larger, new ones when a slot took them.
    fn ensure_working(&mut self) -> Result<(), EngineError> {
        if let Some(s) = self.spare.take_if(|s| s.cap > self.work.cap) {
            self.work = s;
        }
        if self.work.cap == 0 {
            self.work = self.new_seq(SLOT_CAP0.min(self.shape.max_ctx))?;
        }
        Ok(())
    }

    /// Zeroed recurrent states for a new sequence.
    pub fn reset(&mut self) -> Result<(), EngineError> {
        self.ensure_working()?;
        for b in self.work.states() {
            self.ctx.zero_buffer(b).map_err(be)?;
        }
        Ok(())
    }

    pub fn export(&self) -> Result<Vec<u8>, EngineError> {
        let mut out = Vec::new();
        for b in self.work.states() {
            let at = out.len();
            out.resize(at + b.size() as usize, 0u8);
            self.ctx.download(b, 0, &mut out[at..]).map_err(be)?;
        }
        Ok(out)
    }

    /// Loads a blob from `export` back; false (nothing changed) when the sizes differ.
    pub fn import(&self, data: &[u8]) -> Result<bool, EngineError> {
        if self.work.states().map(|b| b.size() as usize).sum::<usize>() != data.len() {
            return Ok(false);
        }
        let mut at = 0usize;
        for b in self.work.states() {
            let n = b.size() as usize;
            self.ctx.upload(b, 0, &data[at..at + n]).map_err(be)?;
            at += n;
        }
        Ok(true)
    }

    pub fn slot_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        if self.slots.len() <= id {
            self.slots.resize_with(id + 1, || None);
        }
        if self.slots[id].is_none() {
            // The slot gets the working buffers after its prompt; that prompt needs some.
            if self.work.cap == 0 {
                match self.ensure_working() {
                    Ok(()) => {}
                    Err(EngineError::SlotsBusy) => return Ok(false),
                    Err(e) => {
                        eprintln!("ocak: slot {id} state not allocated: {e}");
                        return Ok(false);
                    }
                }
            }
            self.slots[id] = Some(SeqSet::default());
        }
        Ok(true)
    }

    /// Exchanges handles: after a slot's prefill this gives it the working buffers and leaves none; around a single step
    /// it swaps the slot's set in and out.
    pub fn slot_swap(&mut self, id: usize) -> Result<(), EngineError> {
        let set = self
            .slots
            .get_mut(id)
            .and_then(Option::as_mut)
            .ok_or_else(|| EngineError::Backend(format!("slot {id} not allocated")))?;
        std::mem::swap(&mut self.work, set);
        Ok(())
    }

    pub fn slot_free(&mut self, id: usize) {
        let Some(s) = self.slots.get_mut(id).and_then(Option::take) else {
            return;
        };
        if self.work.cap == 0 {
            self.work = s;
        } else if s.cap > self.work.cap.max(self.spare.as_ref().map_or(0, |s| s.cap)) {
            self.spare = Some(s);
        }
    }

    /// Makes room for the next token of every step; false when a slot has no state.
    pub fn grow_slots(&mut self, steps: &[SlotStep<'_>]) -> Result<bool, EngineError> {
        for s in steps {
            let need = s.pos + 1;
            if need > self.shape.max_ctx {
                return Err(EngineError::Context(format!("pos {} >= max_ctx {}", s.pos, self.shape.max_ctx)));
            }
            let Some(set) = self.slots.get(s.rec_slot).and_then(Option::as_ref).filter(|s| s.cap > 0) else {
                return Ok(false);
            };
            if need > set.cap {
                let cap = self.cap_for(need);
                let kv = self.grown_kv(&set.kv, cap)?;
                if let Some(set) = self.slots[s.rec_slot].as_mut() {
                    (set.kv, set.cap) = (kv, cap);
                }
            }
        }
        Ok(true)
    }

    /// The sequence and position of every row of a multi-slot step (after `grow_slots`).
    pub fn of_rows(&self, rows: &[RowSeq]) -> Vec<(&SeqSet, u32)> {
        rows.iter()
            .filter_map(|r| Some((self.slots.get(r.slot)?.as_ref()?, r.pos as u32)))
            .collect()
    }

    /// The working buffers a parked sequence of `len` tokens consists of, with the bytes of each.
    fn park_parts(&self, len: usize) -> Vec<(&Buffer, u64)> {
        let pages = len.div_ceil(PAGE_TOKENS) as u64;
        let kv = self.work.kv.iter().zip(self.shape.kv_page_bytes.iter().map(|b| pages * b));
        self.work.states().map(|b| (b, b.size())).chain(kv).collect()
    }

    /// Reads the parts of `park_parts` into `out`, many per submission.
    fn read_parts(&self, len: usize, out: &mut [u8]) -> Result<(), EngineError> {
        const BATCH: usize = 32 << 20;
        let mut rest = out;
        let (mut reads, mut bytes): (Vec<(&Buffer, u64, &mut [u8])>, usize) = (Vec::new(), 0);
        for (b, n) in self.park_parts(len) {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(n as usize);
            rest = tail;
            if !reads.is_empty() && bytes + part.len() > BATCH {
                self.ctx.try_begin().map_err(be)?.finish_and_read(&mut reads).map_err(be)?;
                reads.clear();
                bytes = 0;
            }
            bytes += part.len();
            reads.push((b, 0, part));
        }
        self.ctx.try_begin().map_err(be)?.finish_and_read(&mut reads).map_err(be)
    }

    fn keep_park_buf(&mut self, data: Vec<u8>) {
        if self.park_buf.capacity() < data.capacity() {
            self.park_buf = data;
        }
    }

    pub fn park(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        if len == 0 || len > self.work.cap {
            return Ok(false);
        }
        let need = self.park_parts(len).iter().map(|p| p.1).sum::<u64>();
        let mut data = std::mem::take(&mut self.park_buf);
        if (data.capacity() as u64) < need {
            let ram = need + (2 << 30);
            if crate::gpu_mem::clamp_to_host(ram) < ram {
                return Ok(false); // 2 GiB of RAM stay free
            }
            data = Vec::new();
        }
        data.resize(need as usize, 0);
        self.read_parts(len, &mut data)?;
        if self.parked.len() <= id {
            self.parked.resize_with(id + 1, || None);
        }
        self.parked[id] = Some(Parked { data, len });
        Ok(true)
    }

    pub fn unpark(&mut self, id: usize) -> Result<bool, EngineError> {
        let Some(p) = self.parked.get_mut(id).and_then(Option::take) else {
            return Ok(false);
        };
        self.ensure_working()?;
        self.ensure_cap(p.len)?;
        let mut at = 0;
        for (b, n) in self.park_parts(p.len) {
            self.ctx.upload(b, 0, &p.data[at..at + n as usize]).map_err(be)?;
            at += n as usize;
        }
        self.keep_park_buf(p.data);
        Ok(true)
    }

    pub fn drop_parked(&mut self, id: usize) {
        if let Some(p) = self.parked.get_mut(id).and_then(Option::take) {
            self.keep_park_buf(p.data);
        }
    }

    pub fn parked_bytes(&self) -> u64 {
        self.parked.iter().flatten().map(|p| p.data.len() as u64).sum()
    }
}
