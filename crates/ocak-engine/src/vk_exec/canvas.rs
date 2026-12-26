//! Block diffusion (DiffusionGemma): passes over a canvas.

use super::*;

/// The low-rank adapter NVIDIA publishes for the drafting pass of its diffusion models (`linear_spec_lora`): it changes
/// the attention outputs so that more drafts are right.
pub(super) struct Canvas {
    pre_norm: Buffer,
    /// Gate, up, down.
    ffn: [WeightBuf; 3],
    /// The embedding each position expected in the last step.
    soft: Buffer,
    /// For `CANVAS_ROWS` rows.
    logits: Buffer,
    list: Buffer,
    /// Best token, drawn token, entropy and list length of every position.
    res: Buffer,
}

/// Rows whose logits `denoise` computes together: all 256 would take 268 MB.
const CANVAS_ROWS: usize = 64;

impl Canvas {
    pub(super) fn load(ctx: &Arc<VkContext>, g: &GgufFile, cfg: &ModelConfig, len: usize, most_ff: usize) -> Result<Self, EngineError> {
        let [norm, gate, up, down] = crate::canvas::self_conditioning(g, cfg.n_embd)?;
        if gate.n_rows() > most_ff {
            return Err(EngineError::Unsupported(format!("self_cond width {}", gate.n_rows())));
        }
        let mk = |n: usize| {
            ctx.create_device_buffer(n as u64 * 4)
                .map_err(|e| EngineError::Backend(e.to_string()))
        };
        let rows = len.min(CANVAS_ROWS);
        Ok(Self {
            pre_norm: upload_f32(ctx, g, &norm.name)?,
            ffn: [
                upload_weight(ctx, g, gate, None)?,
                upload_weight(ctx, g, up, None)?,
                upload_weight(ctx, g, down, None)?,
            ],
            soft: mk(len * cfg.n_embd)?,
            logits: mk(rows * cfg.n_vocab)?,
            list: mk(rows * 2 * ocak_vk::CANVAS_LIST as usize)?,
            res: mk(len * 4)?,
        })
    }
}

impl VkExec {
    /// `denoise` with the page table uploaded.
    pub(super) fn run_canvas(&mut self, step: &CanvasStep) -> Result<CanvasGuess, EngineError> {
        let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
        let n = step.tokens.len();
        let (rows, ne) = (n as u32, self.cfg.n_embd as u32);
        let ctx = self.ctx.clone();
        let canvas = || self.canvas.as_ref().expect("checked by denoise");
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        rec.embed_batch(self.embd.ty, &self.embd.buf, step.tokens, &self.x, 0, ne);
        rec.barrier();
        self.maybe_inv_hadamard_embd(&mut rec, rows);
        if !step.first {
            // What the last step expected here, through a small FFN.
            let cv = canvas();
            rec.rms_norm_batch(&cv.soft, 0, &cv.pre_norm, 0, &self.xn, 0, ne, self.cfg.eps, rows);
            rec.barrier();
            let [gate, up, down] = &cv.ffn;
            self.record_ffn(&mut rec, [gate, up, down], &self.o, rows, true);
            rec.add(&self.x, 0, &self.o, 0, rows * ne);
            rec.barrier();
        }
        rec.rms_norm_batch(&self.x, 0, &self.ones, 0, &self.x, 0, ne, self.cfg.eps, rows);
        rec.finish_and_wait().map_err(be)?;

        let l0 = self.submit_layers(step.tokens, step.pos, 0)?;
        let c = &self.cfg;
        let cv = self.canvas.as_ref().expect("checked by denoise");
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_attn_softcap(c.attn_softcap);
        rec.set_attn_vis_end(self.image_vis_end);
        rec.set_defer_barriers(true);
        rec.set_attn_split(false);
        self.record_batch_layers(&mut rec, step.tokens, step.pos, false, l0..self.layers.len(), LastFfn::All)?;
        rec.rms_norm_batch(&self.x, 0, &self.out_norm, 0, &self.xn, 0, ne, c.eps, rows);
        rec.barrier();
        for row0 in (0..rows).step_by(CANVAS_ROWS) {
            let part = (rows - row0).min(CANVAS_ROWS as u32);
            let src = row0 as u64 * ne as u64;
            self.record_lm_head(&mut rec, &self.xn, src, &cv.logits, part, true);
            let bufs = [&cv.logits, &cv.res, &cv.list];
            rec.canvas_sample(bufs, c.n_vocab as u32, step.temp, step.seed, row0, part);
            rec.barrier();
            let bufs = [&*self.embd.buf, &cv.list, &cv.res, &cv.soft];
            rec.embed_soft(self.embd.ty, bufs, ne, c.embd_scale, row0, part);
            rec.barrier();
        }
        let mut res = vec![0u32; n * 4];
        rec.finish_and_read(&mut [(&cv.res, 0, bytemuck::cast_slice_mut(&mut res))])
            .map_err(be)?;
        let rows = res.chunks_exact(4);
        Ok(CanvasGuess {
            best: rows.clone().map(|r| r[0]).collect(),
            drawn: rows.clone().map(|r| r[1]).collect(),
            entropy: rows.map(|r| f32::from_bits(r[2])).collect(),
        })
    }
}
