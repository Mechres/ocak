//! Native ROCm/HIP executor for Qwen4 (`qwen4exp`).
//!
//! The whole per-token layer chain lives on one HIP stream: hyper-connection mix/combine, PLE,
//! DeltaNet, full attention, routed/shared MoE and the output head. Dense and hot expert weights
//! are cached in VRAM; experts of the remaining layers live in host memory behind a small VRAM
//! LRU cache. There is one synchronize per token. Currently the executor only accepts dense
//! contexts up to the model's indexer `top_k`; the engine falls back to the reference executor
//! for longer contexts.

#![cfg(feature = "hip")]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ocak_gguf::{GgmlType, GgufFile, TensorInfo};
use ocak_hip::{HipBuffer, HipContext, HipDenseOps, HipGraphExec, HipHybridOps, HipKernels, HipMoeOps, HipQwen4Ops, HipStream};

use crate::exec::{Executor, Out};
use crate::expert_cache::HipExpertCache;
use crate::qwen4_exec::{Ffn, Hc, Mat, Mixer, Ple};
use crate::EngineError;

const BATCH_Q_BYTES: usize = 1 << 20;

struct Scratch {
    stream: HipStream,
    xq: HipBuffer,
    xsc: HipBuffer,
}

struct PleBufs {
    emb: HipBuffer,
    key: HipBuffer,
    value: HipBuffer,
    keyn: HipBuffer,
    qn: HipBuffer,
    g: HipBuffer,
    nrm: HipBuffer,
}

struct FaBufs {
    x: HipBuffer,
    qfull: HipBuffer,
    q: HipBuffer,
    gate: HipBuffer,
    k: HipBuffer,
    v: HipBuffer,
    attn: HipBuffer,
    out: HipBuffer,
}

struct DnBufs {
    x: HipBuffer,
    qkvz: HipBuffer,
    ba: HipBuffer,
    qkv_conv: HipBuffer,
    dn_out: HipBuffer,
    dn_norm: HipBuffer,
    out: HipBuffer,
}

struct HcBufs {
    x: HipBuffer,
    xn: HipBuffer,
    li: HipBuffer,
    lo: HipBuffer,
    gate: HipBuffer,
    mixed: HipBuffer,
    inj: HipBuffer,
}

struct MoeBufs {
    x: HipBuffer,
    router: HipBuffer,
    ids: HipBuffer,
    wts: HipBuffer,
    gate: HipBuffer,
    up: HipBuffer,
    act: HipBuffer,
    tmp: HipBuffer,
    out: HipBuffer,
    cache_slot_ids: HipBuffer,
    cache_misses: HipBuffer,
    sh_gate: HipBuffer,
    sh_up: HipBuffer,
    sh_act: HipBuffer,
    sh_out: HipBuffer,
    sh_scalar: HipBuffer,
}

pub(crate) struct Qwen4HipBackend {
    ctx: Arc<HipContext>,
    kernels: HipKernels,
    dense: HipDenseOps,
    hops: HipHybridOps,
    moe: HipMoeOps,
    qops: HipQwen4Ops,
    iq_tbl: HipBuffer,
    weights: Mutex<HashMap<String, Arc<HipBuffer>>>,
    /// Full expert tensors in host-pinned (device-visible) memory, used by the grouped MoE kernels.
    full_experts: Mutex<HashMap<String, Arc<HipBuffer>>>,
    /// First N transformer layers keep their full expert tensors in VRAM; later layers use the
    /// host-pinned fallback. Tunable with `OCAK_QWEN4_HIP_EXPERT_VRAM_LAYERS`.
    expert_vram_layers: usize,
    /// Hyper-connection norm vectors keyed by their host pointer (the Vec lives in Qwen4Exec).
    hc_norms: Mutex<HashMap<usize, Arc<HipBuffer>>>,
    /// Persistent per-layer DeltaNet convolution and recurrent states.
    dn_conv_state: Mutex<HashMap<usize, Arc<HipBuffer>>>,
    dn_ssm_state: Mutex<HashMap<usize, Arc<HipBuffer>>>,
    /// Per-layer full-attention KV caches (one K and one V buffer).
    fa_k: Mutex<HashMap<usize, Arc<HipBuffer>>>,
    fa_v: Mutex<HashMap<usize, Arc<HipBuffer>>>,
    /// Current token position, read by the captured full-attention graphs.
    fa_pos: HipBuffer,
    fa_graphs: Mutex<HashMap<usize, HipGraphExec>>,
    /// PLE convolution history per PLE layer.
    ple_hist: Mutex<HashMap<usize, Arc<HipBuffer>>>,
    /// VRAM expert caches for layers whose experts stay in host memory.
    moe_cache: Mutex<HashMap<usize, Arc<HipExpertCache>>>,
    cache_slots: usize,
    /// One captured HIP graph per layer for the MoE FFN; replay removes the per-kernel launch
    /// latency that dominated the first grouped implementation.
    /// One captured HIP graph per hyper-connection mixer (keyed by its norm weight pointer).
    hc_graphs: Mutex<HashMap<usize, HipGraphExec>>,
    /// Graphs for the zero-host-roundtrip path.
    moe_graphs_gpu: Mutex<HashMap<usize, HipGraphExec>>,
    dn_graphs: Mutex<HashMap<usize, HipGraphExec>>,
    scratch: Mutex<Scratch>,
    moe_bufs: Mutex<MoeBufs>,
    hc_bufs: Mutex<HcBufs>,
    dn_bufs: Mutex<DnBufs>,
    fa_bufs: Mutex<FaBufs>,
    ple_bufs: Mutex<PleBufs>,
}

// HipBuffer/HipStream are Send; the mutex-protected state is only touched by one thread at a
// time. Qwen4Exec itself is sent between engine threads, so the backend must be Send.
unsafe impl Send for Qwen4HipBackend {}

fn backend_err(e: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(format!("qwen4 HIP: {e}"))
}

impl Qwen4HipBackend {
    pub(crate) fn new(g: &Arc<GgufFile>) -> Result<Self, EngineError> {
        let ctx = HipContext::new(0).map_err(backend_err)?;
        let kernels = HipKernels::compile(&ctx).map_err(backend_err)?;
        let dense = HipDenseOps::compile(&ctx).map_err(backend_err)?;
        let hops = HipHybridOps::compile(&ctx).map_err(backend_err)?;
        let moe = HipMoeOps::compile(&ctx).map_err(backend_err)?;
        let qops = HipQwen4Ops::compile(&ctx).map_err(backend_err)?;
        let tbl = ocak_gguf::iq_tables::packed_gpu_table();
        let iq_tbl = ctx.buffer_from_slice(&tbl).map_err(backend_err)?;
        let stream = ctx.create_stream().map_err(backend_err)?;
        let xq = ctx.alloc_buffer(BATCH_Q_BYTES).map_err(backend_err)?;
        let xsc = ctx.alloc_buffer(BATCH_Q_BYTES).map_err(backend_err)?;
        let f32buf = |n: usize| ctx.alloc_buffer(n * 4).map_err(backend_err);
        let moe_bufs = MoeBufs {
            x: f32buf(8192)?,
            router: f32buf(256)?,
            ids: ctx.alloc_buffer(8 * 4).map_err(backend_err)?,
            wts: f32buf(8)?,
            cache_slot_ids: ctx.alloc_buffer(32 * 4).map_err(backend_err)?,
            cache_misses: ctx.alloc_buffer((1 + 2 * 32) * 4).map_err(backend_err)?,
            gate: f32buf(8 * 8192)?,
            up: f32buf(8 * 8192)?,
            act: f32buf(8 * 8192)?,
            tmp: f32buf(8 * 8192)?,
            out: f32buf(8192)?,
            sh_gate: f32buf(8192)?,
            sh_up: f32buf(8192)?,
            sh_act: f32buf(8192)?,
            sh_out: f32buf(8192)?,
            sh_scalar: f32buf(4)?,
        };
        let hc_bufs = HcBufs {
            x: f32buf(16384)?,
            xn: f32buf(16384)?,
            li: f32buf(512)?,
            lo: f32buf(512)?,
            gate: f32buf(16384)?,
            mixed: f32buf(8192)?,
            inj: f32buf(16)?,
        };
        let dn_bufs = DnBufs {
            x: f32buf(8192)?,
            qkvz: f32buf(16384)?,
            ba: f32buf(128)?,
            qkv_conv: f32buf(16384)?,
            dn_out: f32buf(8192)?,
            dn_norm: f32buf(8192)?,
            out: f32buf(8192)?,
        };
        let fa_pos = ctx.alloc_buffer(16).map_err(backend_err)?;
        let fa_bufs = FaBufs {
            x: f32buf(8192)?,
            qfull: f32buf(16384)?,
            q: f32buf(8192)?,
            gate: f32buf(8192)?,
            k: f32buf(1024)?,
            v: f32buf(1024)?,
            attn: f32buf(8192)?,
            out: f32buf(8192)?,
        };
        let ple_bufs = PleBufs {
            emb: f32buf(8192)?,
            key: f32buf(16384)?,
            value: f32buf(8192)?,
            keyn: f32buf(16384)?,
            qn: f32buf(16384)?,
            g: f32buf(16384)?,
            nrm: f32buf(16384)?,
        };
        let expert_vram_layers = match std::env::var("OCAK_QWEN4_HIP_EXPERT_VRAM_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(v) => v,
            None => {
                let mem = crate::qwen4_exec::Qwen4Mem::from_gguf(g, 1);
                let total = crate::qwen4_exec::main_layers(g);
                let auto = match (mem, ctx.mem_info().ok()) {
                    (Some(m), Some((free, _))) => {
                        let reserve = (4608u64 << 20) + crate::qwen4_exec::Qwen4Mem::vision_reserve(g);
                        let avail = (free as u64).saturating_sub(m.dense.saturating_add(reserve));
                        let n = (avail / m.expert_layer.max(1)) as usize;
                        let n = n.min(total.unwrap_or(n));
                        eprintln!(
                            "ocak: qwen4 HIP auto: free {} MiB, dense {} MiB, per-layer experts {} MiB, reserve {} MiB -> {} layers",
                            (free as u64) >> 20,
                            m.dense >> 20,
                            m.expert_layer >> 20,
                            reserve >> 20,
                            n
                        );
                        n
                    }
                    _ => 16,
                };
                if let Some(t) = total {
                    eprintln!("ocak: qwen4 HIP expert layers: {auto} of {t} in VRAM (auto from free VRAM)");
                }
                auto
            }
        };
        let cache_slots = std::env::var("OCAK_QWEN4_HIP_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32);
        Ok(Self {
            ctx,
            kernels,
            dense,
            hops,
            moe,
            qops,
            iq_tbl,
            weights: Mutex::new(HashMap::new()),
            full_experts: Mutex::new(HashMap::new()),
            expert_vram_layers,
            hc_norms: Mutex::new(HashMap::new()),
            dn_conv_state: Mutex::new(HashMap::new()),
            dn_ssm_state: Mutex::new(HashMap::new()),
            fa_k: Mutex::new(HashMap::new()),
            fa_v: Mutex::new(HashMap::new()),
            fa_pos,
            fa_graphs: Mutex::new(HashMap::new()),
            ple_hist: Mutex::new(HashMap::new()),
            moe_cache: Mutex::new(HashMap::new()),
            cache_slots,
            hc_graphs: Mutex::new(HashMap::new()),
            moe_graphs_gpu: Mutex::new(HashMap::new()),
            dn_graphs: Mutex::new(HashMap::new()),
            scratch: Mutex::new(Scratch { stream, xq, xsc }),
            moe_bufs: Mutex::new(moe_bufs),
            hc_bufs: Mutex::new(hc_bufs),
            dn_bufs: Mutex::new(dn_bufs),
            fa_bufs: Mutex::new(fa_bufs),
            ple_bufs: Mutex::new(ple_bufs),
        })
    }

    fn wtype(&self, ty: GgmlType) -> Result<ocak_hip::HipWType, EngineError> {
        crate::hip_exec::hip_wtype(ty)
    }

    fn weight_slice(&self, g: &GgufFile, info: &TensorInfo, key: String, off: usize, len: usize) -> Result<Arc<HipBuffer>, EngineError> {
        {
            let map = self.weights.lock().unwrap();
            if let Some(b) = map.get(&key) {
                return Ok(Arc::clone(b));
            }
        }
        let data = g.tensor_data(info);
        let buf = self.ctx.buffer_from_slice(&data[off..off + len]).map_err(backend_err)?;
        let arc = Arc::new(buf);
        let mut map = self.weights.lock().unwrap();
        Ok(map.entry(key).or_insert(arc).clone())
    }

    /// Lazy upload of one complete weight tensor (keyed by GGUF tensor name) to VRAM.
    fn dense_weight(&self, g: &GgufFile, info: &TensorInfo) -> Result<Arc<HipBuffer>, EngineError> {
        self.weight_slice(g, info, info.name.clone(), 0, g.tensor_data(info).len())
    }

    /// Lazy upload of one expert's slice of a stacked `*_exps` tensor.
    fn expert_tensor(&self, g: &GgufFile, info: &TensorInfo, vram: bool) -> Result<Arc<HipBuffer>, EngineError> {
        {
            let map = self.full_experts.lock().unwrap();
            if let Some(b) = map.get(&info.name) {
                return Ok(Arc::clone(b));
            }
        }
        let data = g.tensor_data(info);
        let buf = if vram {
            match self.ctx.buffer_from_slice(data) {
                Ok(b) => b,
                Err(_) => self.ctx.host_mapped_buffer_from_slice(data).map_err(backend_err)?,
            }
        } else {
            self.ctx.host_mapped_buffer_from_slice(data).map_err(backend_err)?
        };
        let arc = Arc::new(buf);
        let mut map = self.full_experts.lock().unwrap();
        Ok(map.entry(info.name.clone()).or_insert(arc).clone())
    }

    fn hc_norm_weight(&self, norm: &[f32]) -> Result<Arc<HipBuffer>, EngineError> {
        let key = norm.as_ptr() as usize;
        {
            let map = self.hc_norms.lock().unwrap();
            if let Some(b) = map.get(&key) {
                return Ok(Arc::clone(b));
            }
        }
        let buf = self.ctx.buffer_from_slice(norm).map_err(backend_err)?;
        let arc = Arc::new(buf);
        let mut map = self.hc_norms.lock().unwrap();
        Ok(map.entry(key).or_insert(arc).clone())
    }

    fn state_buffer(
        map: &Mutex<HashMap<usize, Arc<HipBuffer>>>,
        ctx: &Arc<HipContext>,
        il: usize,
        bytes: usize,
    ) -> Result<Arc<HipBuffer>, EngineError> {
        {
            let m = map.lock().unwrap();
            if let Some(b) = m.get(&il) {
                return Ok(Arc::clone(b));
            }
        }
        let buf = ctx.alloc_buffer(bytes).map_err(backend_err)?;
        buf.zero().map_err(backend_err)?;
        let arc = Arc::new(buf);
        let mut m = map.lock().unwrap();
        Ok(m.entry(il).or_insert(arc).clone())
    }

    /// Zeros the HIP-side DeltaNet states (used when the engine resets recurrent state).
    pub(crate) fn reset_recurrent(&self) -> Result<(), EngineError> {
        for map in [&self.dn_conv_state, &self.dn_ssm_state, &self.ple_hist] {
            let m = map.lock().unwrap();
            for b in m.values() {
                b.zero().map_err(backend_err)?;
            }
        }
        Ok(())
    }

    /// GPU Qwen4 full attention for one layer: interleaved Q/gate projection, QK RMSNorm,
    /// split-half RoPE, KV-cache append, dense GQA attention and output gate. This path is
    /// selected only for short contexts (pos <= 8191, max_ctx <= 8192); sparse indexer
    /// selection for longer contexts remains on the CPU reference path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn synchronize(&self) -> Result<(), EngineError> {
        let s = self.scratch.lock().unwrap();
        s.stream.synchronize().map_err(backend_err)
    }

    /// Hyper-connection combine entirely on GPU: res += block * 2*sigmoid(inject).
    pub(crate) fn hc_combine_gpu(
        &self,
        res: &HipBuffer,
        block: &HipBuffer,
        inject: &HipBuffer,
        streams: usize,
        n: usize,
    ) -> Result<(), EngineError> {
        let s = self.scratch.lock().unwrap();
        self.qops
            .hc_combine(&s.stream, res, block, inject, streams as u32, n as u32)
            .map_err(backend_err)
    }

    /// GPU PLE layer: key/value projections, grouped RMSNorm, gate, conv history and residual add.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_apply_gpu(
        &self,
        g: &GgufFile,
        p: &Ple,
        il: usize,
        res: &HipBuffer,
        emb: &HipBuffer,
        n_embd: usize,
        streams: usize,
        eps: f32,
        conv_k: usize,
        dil: usize,
    ) -> Result<(), EngineError> {
        let k = p.key.info.ne[0] as usize;
        let key_rows = p.key.info.ne[1] as usize;
        let value_rows = p.value.info.ne[1] as usize;
        let ch = streams * n_embd;
        if k != n_embd || key_rows != ch || value_rows != n_embd || conv_k < 2 || dil == 0 {
            return Err(backend_err("unsupported PLE geometry"));
        }
        let w_key = self.dense_weight(g, &p.key.info)?;
        let w_val = self.dense_weight(g, &p.value.info)?;
        let norm_key = self.hc_norm_weight(&p.norm_key)?;
        let norm_query = self.hc_norm_weight(&p.norm_query)?;
        let norm_conv = self.hc_norm_weight(&p.norm_conv)?;
        let conv_w = self.hc_norm_weight(&p.conv)?;
        let ty_key = self.wtype(p.key.info.ty)?;
        let ty_val = self.wtype(p.value.info.ty)?;
        let hist = Self::state_buffer(&self.ple_hist, &self.ctx, il, (conv_k - 1) * dil * ch * 4)?;
        let s = self.scratch.lock().unwrap();
        let pb = self.ple_bufs.lock().unwrap();
        let st = &s.stream;
        pb.emb.copy_from_at_async(0, emb, 0, n_embd * 4, st).map_err(backend_err)?;
        self.kernels
            .quant_q8(st, &pb.emb, &s.xq, &s.xsc, (n_embd / 32) as u32)
            .map_err(backend_err)?;
        self.kernels
            .qmv(
                ty_key,
                st,
                &w_key,
                &pb.emb,
                &s.xq,
                &s.xsc,
                &pb.key,
                n_embd as u32,
                key_rows as u32,
                1,
            )
            .map_err(backend_err)?;
        self.kernels
            .qmv(
                ty_val,
                st,
                &w_val,
                &pb.emb,
                &s.xq,
                &s.xsc,
                &pb.value,
                n_embd as u32,
                value_rows as u32,
                1,
            )
            .map_err(backend_err)?;
        self.qops
            .rms_norm_groups(st, &pb.key, &norm_key, &pb.keyn, n_embd as u32, streams as u32, eps)
            .map_err(backend_err)?;
        self.qops
            .rms_norm_groups(st, res, &norm_query, &pb.qn, n_embd as u32, streams as u32, eps)
            .map_err(backend_err)?;
        self.qops
            .ple_gate(st, &pb.keyn, &pb.qn, &pb.value, &pb.g, n_embd as u32, streams as u32)
            .map_err(backend_err)?;
        self.qops
            .rms_norm_groups(st, &pb.g, &norm_conv, &pb.nrm, n_embd as u32, streams as u32, eps)
            .map_err(backend_err)?;
        self.qops
            .ple_conv(st, &hist, &pb.nrm, &conv_w, &pb.g, res, ch as u32, conv_k as u32, dil as u32)
            .map_err(backend_err)?;
        Ok(())
    }

    /// GPU hyper-connection mixer taking an activation already on the device and writing the
    /// result back to device buffers (no host roundtrip; one graph replay).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_mix_launch(
        &self,
        g: &GgufFile,
        hcw: &Hc,
        x: &HipBuffer,
        out: &HipBuffer,
        inj_out: &HipBuffer,
        n_embd: usize,
        streams: usize,
        eps: f32,
    ) -> Result<(), EngineError> {
        let (down, n_inj) = match (&hcw.down_inject, &hcw.down) {
            (Some(d), _) => (d, streams),
            (None, Some(d)) => (d, 0),
            _ => return Err(backend_err("hyper-connection without down projection")),
        };
        let rows = down.info.ne[1] as usize;
        if n_inj > rows {
            return Err(backend_err("hyper-connection inject larger than down rows"));
        }
        let n_lo = rows - n_inj;
        if n_lo == 0 || !n_lo.is_multiple_of(32) || !(streams * n_embd).is_multiple_of(32) {
            return Err(backend_err("unsupported hyper-connection geometry"));
        }
        let w_down = self.dense_weight(g, &down.info)?;
        let w_up = self.dense_weight(g, &hcw.up.info)?;
        let norm_w = self.hc_norm_weight(&hcw.norm)?;
        let ty_down = self.wtype(down.info.ty)?;
        let ty_up = self.wtype(hcw.up.info.ty)?;
        let inv = 1.0 / streams as f32;
        let up_rows = hcw.up.info.ne[1] as usize;
        let key = hcw.norm.as_ptr() as usize;
        let s = self.scratch.lock().unwrap();
        let hc = self.hc_bufs.lock().unwrap();
        let st = &s.stream;
        hc.x.copy_from_at_async(0, x, 0, streams * n_embd * 4, st).map_err(backend_err)?;
        let qops = &self.qops;
        let kernels = &self.kernels;
        let launch = |st: &HipStream| -> Result<(), ocak_hip::HipError> {
            qops.rms_norm_groups(st, &hc.x, &norm_w, &hc.xn, n_embd as u32, streams as u32, eps)?;
            kernels.quant_q8(st, &hc.xn, &s.xq, &s.xsc, ((streams * n_embd) / 32) as u32)?;
            kernels.qmv(
                ty_down,
                st,
                &w_down,
                &hc.xn,
                &s.xq,
                &s.xsc,
                &hc.li,
                (streams * n_embd) as u32,
                rows as u32,
                1,
            )?;
            qops.hc_lo(st, &hc.li, &hc.lo, &hc.inj, n_lo as u32, n_inj as u32, inv)?;
            kernels.quant_q8(st, &hc.lo, &s.xq, &s.xsc, (n_lo / 32) as u32)?;
            kernels.qmv(ty_up, st, &w_up, &hc.lo, &s.xq, &s.xsc, &hc.gate, n_lo as u32, up_rows as u32, 1)?;
            qops.hc_gate_mix(st, &hc.xn, &hc.gate, &hc.mixed, n_embd as u32, streams as u32, inv)?;
            Ok(())
        };
        let mut graphs = self.hc_graphs.lock().unwrap();
        match graphs.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => {
                e.get().launch(st).map_err(backend_err)?;
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let graph = st.capture_graph(launch).map_err(backend_err)?;
                graph.launch(st).map_err(backend_err)?;
                e.insert(graph);
            }
        }
        out.copy_from_at_async(0, &hc.mixed, 0, n_embd * 4, st).map_err(backend_err)?;
        if n_inj > 0 {
            inj_out.copy_from_at_async(0, &hc.inj, 0, n_inj * 4, st).map_err(backend_err)?;
        }
        Ok(())
    }

    /// GPU DeltaNet launch for the zero-host-roundtrip path; one graph per layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_attn_launch(
        &self,
        g: &GgufFile,
        mixer: &Mixer,
        il: usize,
        x: &HipBuffer,
        out: &HipBuffer,
        kh: usize,
        vh: usize,
        dim: usize,
        conv_k: usize,
        eps: f32,
    ) -> Result<(), EngineError> {
        let Mixer::Linear {
            qkvz,
            conv1d,
            dt_bias,
            a,
            beta_alpha,
            norm,
            out: out_w,
        } = mixer
        else {
            return Err(backend_err("linear_attn called on a full-attention layer"));
        };
        let k_total = kh * dim;
        let v_dim = vh * dim;
        let conv_ch = 2 * k_total + v_dim;
        let qkvz_rows = qkvz.info.ne[1] as usize;
        if qkvz_rows < conv_ch + v_dim || qkvz_rows > 16384 || conv_ch > 16384 || v_dim > 8192 {
            return Err(backend_err("unsupported DeltaNet dimensions"));
        }
        let w_qkvz = self.dense_weight(g, &qkvz.info)?;
        let w_ba = self.dense_weight(g, &beta_alpha.info)?;
        let w_out = self.dense_weight(g, &out_w.info)?;
        let conv_w = self.hc_norm_weight(conv1d)?;
        let dt_b = self.hc_norm_weight(dt_bias)?;
        let a_w = self.hc_norm_weight(a)?;
        let norm_w = self.hc_norm_weight(norm)?;
        let conv_state = Self::state_buffer(&self.dn_conv_state, &self.ctx, il, conv_ch * (conv_k - 1) * 4)?;
        let ssm_state = Self::state_buffer(&self.dn_ssm_state, &self.ctx, il, vh * dim * dim * 4)?;
        let ty_qkvz = self.wtype(qkvz.info.ty)?;
        let ty_ba = self.wtype(beta_alpha.info.ty)?;
        let ty_out = self.wtype(out_w.info.ty)?;
        let out_rows = out_w.info.ne[1] as usize;
        let n_embd = x.size() / 4;

        let s = self.scratch.lock().unwrap();
        let dn = self.dn_bufs.lock().unwrap();
        let st = &s.stream;
        dn.x.copy_from_at_async(0, x, 0, n_embd * 4, st).map_err(backend_err)?;
        let qops = &self.qops;
        let kernels = &self.kernels;
        let hops = &self.hops;
        let launch = |st: &HipStream| -> Result<(), ocak_hip::HipError> {
            kernels.quant_q8(st, &dn.x, &s.xq, &s.xsc, (n_embd / 32) as u32)?;
            kernels.qmv(
                ty_qkvz,
                st,
                &w_qkvz,
                &dn.x,
                &s.xq,
                &s.xsc,
                &dn.qkvz,
                n_embd as u32,
                qkvz_rows as u32,
                1,
            )?;
            kernels.qmv(ty_ba, st, &w_ba, &dn.x, &s.xq, &s.xsc, &dn.ba, n_embd as u32, (2 * vh) as u32, 1)?;
            let qkv_raw = dn.qkvz.sub_buffer(0, conv_ch * 4)?;
            let z = dn.qkvz.sub_buffer(conv_ch * 4, v_dim * 4)?;
            let beta = dn.ba.sub_buffer(0, vh * 4)?;
            let alpha = dn.ba.sub_buffer(vh * 4, vh * 4)?;
            hops.ssm_conv_silu(st, &qkv_raw, &conv_w, &conv_state, &dn.qkv_conv, conv_ch as u32, conv_k as u32, 1)?;
            hops.deltanet_step(
                st,
                &dn.qkv_conv,
                &alpha,
                &beta,
                &dt_b,
                &a_w,
                &ssm_state,
                &dn.dn_out,
                kh as u32,
                vh as u32,
                dim as u32,
                eps,
                1,
            )?;
            qops.gated_rms_norm_sigmoid(st, &dn.dn_out, &norm_w, &z, &dn.dn_norm, vh as u32, dim as u32, eps)?;
            kernels.quant_q8(st, &dn.dn_norm, &s.xq, &s.xsc, (v_dim / 32) as u32)?;
            kernels.qmv(
                ty_out,
                st,
                &w_out,
                &dn.dn_norm,
                &s.xq,
                &s.xsc,
                &dn.out,
                v_dim as u32,
                out_rows as u32,
                1,
            )?;
            Ok(())
        };
        let mut graphs = self.dn_graphs.lock().unwrap();
        match graphs.entry(il) {
            std::collections::hash_map::Entry::Occupied(e) => {
                e.get().launch(st).map_err(backend_err)?;
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let graph = st.capture_graph(launch).map_err(backend_err)?;
                graph.launch(st).map_err(backend_err)?;
                e.insert(graph);
            }
        }
        out.copy_from_at_async(0, &dn.out, 0, out_rows * 4, st).map_err(backend_err)?;
        Ok(())
    }

    /// GPU full attention launch for the zero-host-roundtrip path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn full_attn_launch(
        &self,
        g: &GgufFile,
        mixer: &Mixer,
        il: usize,
        x: &HipBuffer,
        out: &HipBuffer,
        pos: usize,
        n_embd: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        n_rot: usize,
        rope_base: f32,
        eps: f32,
        max_ctx: usize,
    ) -> Result<(), EngineError> {
        let _ = pos;
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            idx: _,
        } = mixer
        else {
            return Err(backend_err("full_attn called on a linear-attention layer"));
        };
        let q_rows = q.info.ne[1] as usize;
        let k_rows = k.info.ne[1] as usize;
        let v_rows = v.info.ne[1] as usize;
        let o_rows = o.info.ne[1] as usize;
        if q_rows != 2 * nh * hd
            || k_rows != nkv * hd
            || v_rows != nkv * hd
            || o_rows != n_embd
            || nh == 0
            || nkv == 0
            || !nh.is_multiple_of(nkv)
            || hd > 256
            || max_ctx > 8192
        {
            return Err(backend_err("unsupported full-attention geometry"));
        }
        let kv_bytes = max_ctx * nkv * hd * 4;
        let kc = Self::state_buffer(&self.fa_k, &self.ctx, il, kv_bytes)?;
        let vc = Self::state_buffer(&self.fa_v, &self.ctx, il, kv_bytes)?;
        let wq = self.dense_weight(g, &q.info)?;
        let wk = self.dense_weight(g, &k.info)?;
        let wv = self.dense_weight(g, &v.info)?;
        let wo = self.dense_weight(g, &o.info)?;
        let qn_w = self.hc_norm_weight(q_norm)?;
        let kn_w = self.hc_norm_weight(k_norm)?;
        let ty_q = self.wtype(q.info.ty)?;
        let ty_k = self.wtype(k.info.ty)?;
        let ty_v = self.wtype(v.info.ty)?;
        let ty_o = self.wtype(o.info.ty)?;
        let s = self.scratch.lock().unwrap();
        let fa = self.fa_bufs.lock().unwrap();
        let st = &s.stream;
        fa.x.copy_from_at_async(0, x, 0, n_embd * 4, st).map_err(backend_err)?;
        let qops = &self.qops;
        let kernels = &self.kernels;
        let dense = &self.dense;
        let hops = &self.hops;
        let pos_buf = &self.fa_pos;
        let launch = |st: &HipStream| -> Result<(), ocak_hip::HipError> {
            kernels.quant_q8(st, &fa.x, &s.xq, &s.xsc, (n_embd / 32) as u32)?;
            kernels.qmv(ty_q, st, &wq, &fa.x, &s.xq, &s.xsc, &fa.qfull, n_embd as u32, q_rows as u32, 1)?;
            kernels.qmv(ty_k, st, &wk, &fa.x, &s.xq, &s.xsc, &fa.k, n_embd as u32, k_rows as u32, 1)?;
            kernels.qmv(ty_v, st, &wv, &fa.x, &s.xq, &s.xsc, &fa.v, n_embd as u32, v_rows as u32, 1)?;
            hops.split_qg(st, &fa.qfull, &fa.q, &fa.gate, nh as u32, hd as u32, 1)?;
            dense.rms_norm_heads(st, &fa.q, &qn_w, hd as u32, nh as u32, eps)?;
            dense.rms_norm_heads(st, &fa.k, &kn_w, hd as u32, nkv as u32, eps)?;
            qops.rope_pos(st, &fa.q, pos_buf, nh as u32, hd as u32, n_rot as u32, rope_base)?;
            qops.rope_pos(st, &fa.k, pos_buf, nkv as u32, hd as u32, n_rot as u32, rope_base)?;
            qops.kv_write_pos_buf(st, &fa.k, &fa.v, &kc, &vc, pos_buf, nkv as u32, hd as u32)?;
            qops.attention_dense_pos_buf(
                st,
                &fa.q,
                &kc,
                &vc,
                &fa.attn,
                pos_buf,
                max_ctx as u32,
                nh as u32,
                nkv as u32,
                hd as u32,
                1.0 / (hd as f32).sqrt(),
            )?;
            hops.mul_sigmoid(st, &fa.attn, &fa.gate, (nh * hd) as u32)?;
            kernels.quant_q8(st, &fa.attn, &s.xq, &s.xsc, ((nh * hd) / 32) as u32)?;
            kernels.qmv(ty_o, st, &wo, &fa.attn, &s.xq, &s.xsc, &fa.out, (nh * hd) as u32, o_rows as u32, 1)?;
            Ok(())
        };
        let mut graphs = self.fa_graphs.lock().unwrap();
        match graphs.entry(il) {
            std::collections::hash_map::Entry::Occupied(e) => {
                e.get().launch(st).map_err(backend_err)?;
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let graph = st.capture_graph(launch).map_err(backend_err)?;
                graph.launch(st).map_err(backend_err)?;
                e.insert(graph);
            }
        }
        out.copy_from_at_async(0, &fa.out, 0, o_rows * 4, st).map_err(backend_err)?;
        Ok(())
    }

    pub(crate) fn set_pos(&self, pos: u32) -> Result<(), EngineError> {
        self.fa_pos.upload(&pos.to_le_bytes()).map_err(backend_err)
    }

    /// GPU MoE launch for the zero-host-roundtrip path: the shared-expert gate dot is also
    /// computed on the GPU, and one captured graph is replayed per layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_ffn_launch(
        &self,
        g: &GgufFile,
        f: &Ffn,
        x: &HipBuffer,
        out: &HipBuffer,
        n_used: usize,
        n_exp: usize,
        n_embd: usize,
        n_ffe: usize,
        il: usize,
    ) -> Result<(), EngineError> {
        let k_gu = f.gate_exps.info.ne[0] as usize;
        let m_gu = f.gate_exps.info.ne[1] as usize;
        let k_d = f.down_exps.info.ne[0] as usize;
        let m_d = f.down_exps.info.ne[1] as usize;
        let rb_gu = f.gate_exps.info.ty.row_bytes(k_gu).ok_or_else(|| backend_err("bad expert row"))?;
        let rb_d = f.down_exps.info.ty.row_bytes(k_d).ok_or_else(|| backend_err("bad down row"))?;
        let slice_g = (rb_gu * m_gu) as u64;
        let slice_u = (f.up_exps.info.ty.row_bytes(k_gu).ok_or_else(|| backend_err("bad up row"))? * m_gu) as u64;
        let slice_d = (rb_d * m_d) as u64;
        let w_router = self.dense_weight(g, &f.router.info)?;
        let w_sh_gate = self.dense_weight(g, &f.gate_sh.info)?;
        let w_sh_up = self.dense_weight(g, &f.up_sh.info)?;
        let w_sh_down = self.dense_weight(g, &f.down_sh.info)?;
        let w_dot = self.hc_norm_weight(&f.gate_sh_inp)?;
        let vram = il < self.expert_vram_layers;
        let wg = self.expert_tensor(g, &f.gate_exps.info, vram)?;
        let wu = self.expert_tensor(g, &f.up_exps.info, vram)?;
        let wd = self.expert_tensor(g, &f.down_exps.info, vram)?;
        let ty_g = self.wtype(f.gate_exps.info.ty)?;
        let ty_u = self.wtype(f.up_exps.info.ty)?;
        let ty_d = self.wtype(f.down_exps.info.ty)?;
        let ty_r = self.wtype(f.router.info.ty)?;
        let ty_sg = self.wtype(f.gate_sh.info.ty)?;
        let ty_su = self.wtype(f.up_sh.info.ty)?;
        let ty_sd = self.wtype(f.down_sh.info.ty)?;
        let use_cache = !vram && self.cache_slots >= n_used && n_used <= 32;
        let cache = if use_cache {
            let slices = [slice_g, slice_u, slice_d];
            let mut caches = self.moe_cache.lock().unwrap();
            if let Some(c) = caches.get(&il) {
                Some(c.clone())
            } else {
                match HipExpertCache::new(&self.ctx, &slices, n_exp, self.cache_slots) {
                    Some(c) => {
                        let c = Arc::new(c);
                        caches.insert(il, c.clone());
                        Some(c)
                    }
                    None => None,
                }
            }
        } else {
            None
        };
        let s = self.scratch.lock().unwrap();
        let mb = self.moe_bufs.lock().unwrap();
        let st = &s.stream;
        mb.x.copy_from_at_async(0, x, 0, n_embd * 4, st).map_err(backend_err)?;
        let launch = |st: &HipStream| -> Result<(), ocak_hip::HipError> {
            self.kernels.quant_q8(st, &mb.x, &s.xq, &s.xsc, (n_embd / 32) as u32)?;
            self.kernels.qmv(
                ty_r,
                st,
                &w_router,
                &mb.x,
                &s.xq,
                &s.xsc,
                &mb.router,
                n_embd as u32,
                n_exp as u32,
                1,
            )?;
            self.moe
                .moe_topk_softmax(st, &mb.router, &mb.ids, &mb.wts, n_exp as u32, n_used as u32, 1.0, None, 1)?;
            let (ids_buf, g_buf, u_buf, d_buf): (&HipBuffer, &HipBuffer, &HipBuffer, &HipBuffer) = match &cache {
                Some(c) => {
                    c.record(
                        st,
                        &self.moe,
                        &mb.ids,
                        &mb.cache_slot_ids,
                        &mb.cache_misses,
                        n_used as u32,
                        n_exp as u32,
                        &[wg.as_ref(), wu.as_ref(), wd.as_ref()],
                        &[slice_g, slice_u, slice_d],
                    )?;
                    (&mb.cache_slot_ids, &c.bufs[0], &c.bufs[1], &c.bufs[2])
                }
                None => (&mb.ids, wg.as_ref(), wu.as_ref(), wd.as_ref()),
            };
            if !self.moe.qmv_id_q8_batch(
                st,
                ty_g,
                g_buf,
                &s.xq,
                &s.xsc,
                &self.iq_tbl,
                ids_buf,
                0,
                n_used as u32,
                &mb.gate,
                0,
                k_gu as u32,
                m_gu as u32,
                slice_g,
                0,
            )? {
                self.moe.qmv_id_batch(
                    st,
                    ty_g,
                    g_buf,
                    &self.iq_tbl,
                    ids_buf,
                    0,
                    n_used as u32,
                    &mb.x,
                    0,
                    0,
                    &mb.gate,
                    0,
                    k_gu as u32,
                    m_gu as u32,
                    slice_g,
                )?;
            }
            if !self.moe.qmv_id_q8_batch(
                st,
                ty_u,
                u_buf,
                &s.xq,
                &s.xsc,
                &self.iq_tbl,
                ids_buf,
                0,
                n_used as u32,
                &mb.up,
                0,
                k_gu as u32,
                m_gu as u32,
                slice_u,
                0,
            )? {
                self.moe.qmv_id_batch(
                    st,
                    ty_u,
                    u_buf,
                    &self.iq_tbl,
                    ids_buf,
                    0,
                    n_used as u32,
                    &mb.x,
                    0,
                    0,
                    &mb.up,
                    0,
                    k_gu as u32,
                    m_gu as u32,
                    slice_u,
                )?;
            }
            self.dense
                .swiglu_q8(st, &mb.gate, &mb.up, &mb.act, &s.xq, &s.xsc, (n_used * m_gu) as u32)?;
            if !self.moe.qmv_id_q8_batch(
                st,
                ty_d,
                d_buf,
                &s.xq,
                &s.xsc,
                &self.iq_tbl,
                ids_buf,
                0,
                n_used as u32,
                &mb.tmp,
                0,
                k_d as u32,
                m_d as u32,
                slice_d,
                (m_gu / 32) as u32,
            )? {
                self.moe.qmv_id_batch(
                    st,
                    ty_d,
                    d_buf,
                    &self.iq_tbl,
                    ids_buf,
                    0,
                    n_used as u32,
                    &mb.act,
                    0,
                    m_gu as u32,
                    &mb.tmp,
                    0,
                    k_d as u32,
                    m_d as u32,
                    slice_d,
                )?;
            }
            self.moe
                .add_scaled_id(st, &mb.out, 0, &mb.tmp, 0, &mb.wts, n_embd as u32, 0, n_used as u32, true, 1)?;
            self.kernels.quant_q8(st, &mb.x, &s.xq, &s.xsc, (n_embd / 32) as u32)?;
            self.kernels.qmv(
                ty_sg,
                st,
                &w_sh_gate,
                &mb.x,
                &s.xq,
                &s.xsc,
                &mb.sh_gate,
                n_embd as u32,
                n_ffe as u32,
                1,
            )?;
            self.kernels
                .qmv(ty_su, st, &w_sh_up, &mb.x, &s.xq, &s.xsc, &mb.sh_up, n_embd as u32, n_ffe as u32, 1)?;
            self.dense
                .swiglu_q8(st, &mb.sh_gate, &mb.sh_up, &mb.sh_act, &s.xq, &s.xsc, n_ffe as u32)?;
            self.kernels.qmv(
                ty_sd,
                st,
                &w_sh_down,
                &mb.sh_act,
                &s.xq,
                &s.xsc,
                &mb.sh_out,
                n_ffe as u32,
                n_embd as u32,
                1,
            )?;
            self.qops.dot_f32(st, &mb.x, &w_dot, &mb.sh_scalar, n_embd as u32)?;
            self.hops.mul_head_sigmoid(st, &mb.sh_out, &mb.sh_scalar, 1, n_embd as u32, 1)?;
            self.dense.add(st, &mb.out, &mb.sh_out, &mb.out, n_embd as u32)?;
            Ok(())
        };
        let mut graphs = self.moe_graphs_gpu.lock().unwrap();
        match graphs.entry(il) {
            std::collections::hash_map::Entry::Occupied(e) => {
                e.get().launch(st).map_err(backend_err)?;
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                let graph = st.capture_graph(launch).map_err(backend_err)?;
                graph.launch(st).map_err(backend_err)?;
                e.insert(graph);
            }
        }
        out.copy_from_at_async(0, &mb.out, 0, n_embd * 4, st).map_err(backend_err)?;
        Ok(())
    }

    /// Runs the LM head on the GPU from an activation buffer.
    pub(crate) fn output_logits(
        &self,
        g: &GgufFile,
        mat: &Mat,
        hidden: &HipBuffer,
        logits: &HipBuffer,
        n_embd: usize,
    ) -> Result<(), EngineError> {
        let w = self.dense_weight(g, &mat.info)?;
        let ty = self.wtype(mat.info.ty)?;
        let rows = mat.info.ne[1] as usize;
        let s = self.scratch.lock().unwrap();
        self.kernels
            .quant_q8(&s.stream, hidden, &s.xq, &s.xsc, (n_embd / 32) as u32)
            .map_err(backend_err)?;
        self.kernels
            .qmv(ty, &s.stream, &w, hidden, &s.xq, &s.xsc, logits, n_embd as u32, rows as u32, 1)
            .map_err(backend_err)
    }
}

/// Native Qwen4 HIP executor with the whole per-token layer chain on the GPU.
///
/// PLE (one layer in this model) still uses the CPU n-gram table gather and reference apply;
/// every other layer operation stays on the HIP stream, with one synchronize per token.
pub struct Qwen4HipExec {
    cpu: crate::qwen4_exec::Qwen4Exec,
    hip: Qwen4HipBackend,
    res: HipBuffer,
    mixed: HipBuffer,
    block: HipBuffer,
    inj1: HipBuffer,
    inj2: HipBuffer,
    hidden_gpu: HipBuffer,
    logits_gpu: HipBuffer,
    ple_emb_gpu: HipBuffer,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    max_ctx: usize,
}

impl Qwen4HipExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cpu = crate::qwen4_exec::Qwen4Exec::new(Arc::clone(&g), max_ctx)?;
        let (_, _, idx_top_k, _) = cpu.idx_params();
        if max_ctx > idx_top_k.max(1) {
            return Err(EngineError::Unsupported(
                "qwen4 HIP fast path currently supports only dense (<= top_k) contexts".into(),
            ));
        }
        let (n_embd, hc_streams, _, _, _, _) = cpu.dims();
        let n_vocab = cpu.weights().1.info.ne[1] as usize;
        let hip = Qwen4HipBackend::new(&g)?;
        let ctx = Arc::clone(&hip.ctx);
        let f32buf = |n: usize| ctx.alloc_buffer(n * 4).map_err(backend_err);
        let res = f32buf(hc_streams * n_embd)?;
        let mixed = f32buf(n_embd)?;
        let block = f32buf(n_embd)?;
        let inj1 = f32buf(hc_streams)?;
        let inj2 = f32buf(hc_streams)?;
        let hidden_gpu = f32buf(n_embd)?;
        let logits_gpu = f32buf(n_vocab)?;
        let ple_emb_gpu = f32buf(n_embd)?;
        Ok(Self {
            cpu,
            hip,
            res,
            mixed,
            block,
            inj1,
            inj2,
            hidden_gpu,
            logits_gpu,
            ple_emb_gpu,
            hidden: vec![0f32; n_embd],
            logits: vec![0f32; n_vocab],
            max_ctx,
        })
    }
}

impl Executor for Qwen4HipExec {
    fn name(&self) -> String {
        "HIP (qwen4exp, ROCm graph)".into()
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        Executor::reset_recurrent(&mut self.cpu)?;
        self.hip.reset_recurrent()?;
        Ok(())
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.cpu.set_delta(delta);
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let emb = self.cpu.embed_row(token);
        let rpos = pos as i64 + self.cpu.rope_delta();
        let ple_e = self.cpu.begin_input(token, pos, [rpos as i32; 3])?;
        let (n_embd, hc_streams, nh, nkv, hd, n_rot) = self.cpu.dims();
        let (kh, vh, dim, conv_k) = self.cpu.ssm_dims();
        let eps = self.cpu.eps_base().0;
        let rope_base = self.cpu.rope_base();
        let max_ctx = self.max_ctx;

        let mut res_init = Vec::with_capacity(hc_streams * n_embd);
        for _ in 0..hc_streams {
            res_init.extend_from_slice(&emb);
        }
        self.res.upload(bytemuck::cast_slice(&res_init)).map_err(backend_err)?;
        self.hip.set_pos(rpos as u32)?;
        if let Some(pe) = &ple_e {
            if pe.len() > n_embd {
                return Err(EngineError::Unsupported("PLE embedding wider than n_embd".into()));
            }
            self.ple_emb_gpu.upload(bytemuck::cast_slice(pe)).map_err(backend_err)?;
        }

        let n_layer = self.cpu.weights().0.len();
        for il in 0..n_layer {
            let has_ple = {
                let (layers, _, _) = self.cpu.weights();
                layers[il].ple.is_some()
            };
            if has_ple {
                let (conv_k, dil, _) = self.cpu.ple_params().unwrap();
                let g = self.cpu.gguf();
                let (layers, _, _) = self.cpu.weights();
                let p = layers[il].ple.as_ref().unwrap();
                self.hip
                    .ple_apply_gpu(g, p, il, &self.res, &self.ple_emb_gpu, n_embd, hc_streams, eps, conv_k, dil)?;
            }
            let g = self.cpu.gguf();
            let (layers, _, _) = self.cpu.weights();
            let layer = &layers[il];
            self.hip
                .hc_mix_launch(g, &layer.hc_attn, &self.res, &self.mixed, &self.inj1, n_embd, hc_streams, eps)?;
            match &layer.mixer {
                Mixer::Linear { .. } => {
                    self.hip
                        .linear_attn_launch(g, &layer.mixer, il, &self.mixed, &self.block, kh, vh, dim, conv_k, eps)?;
                }
                Mixer::Full { .. } => {
                    self.hip.full_attn_launch(
                        g,
                        &layer.mixer,
                        il,
                        &self.mixed,
                        &self.block,
                        rpos as usize,
                        n_embd,
                        nh,
                        nkv,
                        hd,
                        n_rot,
                        rope_base,
                        eps,
                        max_ctx,
                    )?;
                }
            }
            self.hip.hc_combine_gpu(&self.res, &self.block, &self.inj1, hc_streams, n_embd)?;
            self.hip
                .hc_mix_launch(g, &layer.hc_ffn, &self.res, &self.mixed, &self.inj2, n_embd, hc_streams, eps)?;
            let (n_exp, n_used) = self.cpu.n_expert_used();
            let n_ffe = layer.ffn.gate_sh.info.ne[1] as usize;
            self.hip
                .moe_ffn_launch(g, &layer.ffn, &self.mixed, &self.block, n_used, n_exp, n_embd, n_ffe, il)?;
            self.hip.hc_combine_gpu(&self.res, &self.block, &self.inj2, hc_streams, n_embd)?;
        }
        let g = self.cpu.gguf();
        let (_, out_mat, head) = self.cpu.weights();
        self.hip
            .hc_mix_launch(g, head, &self.res, &self.hidden_gpu, &self.inj1, n_embd, hc_streams, eps)?;
        if out.logits {
            self.hip.output_logits(g, out_mat, &self.hidden_gpu, &self.logits_gpu, n_embd)?;
        }
        self.hip.synchronize()?;
        self.hidden_gpu
            .download(bytemuck::cast_slice_mut(&mut self.hidden))
            .map_err(backend_err)?;
        if out.logits {
            self.logits_gpu
                .download(bytemuck::cast_slice_mut(&mut self.logits))
                .map_err(backend_err)?;
        }
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        _embd: &[f32],
        _deepstack: &[&[f32]],
        _pos: usize,
        _rope: [i32; 3],
        _page_table: &[u32],
        _out: Out,
    ) -> Result<(), EngineError> {
        Err(EngineError::Unsupported(
            "qwen4 HIP fast path does not support image embeddings yet".into(),
        ))
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}
