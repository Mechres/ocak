//! The adapter that Nemotron-Labs-Diffusion drafts with.

use super::*;

pub(super) struct MaskLora {
    /// Per layer the two factors, the scale being part of the second.
    pub(super) layers: Vec<(WeightBuf, WeightBuf)>,
    pub(super) mid: Buffer,
    pub(super) out: Buffer,
}

impl MaskLora {
    /// From `linear_spec_lora/` beside the model or the folder `OCAK_SELF_DRAFT_LORA` (`0` = do not use one).
    pub(super) fn load(ctx: &Arc<VkContext>, g: &GgufFile, cfg: &ModelConfig) -> Option<Self> {
        let dir = match std::env::var_os("OCAK_SELF_DRAFT_LORA") {
            Some(p) if p == "0" => return None,
            Some(p) => std::path::PathBuf::from(p),
            None => g.path.with_file_name("linear_spec_lora"),
        };
        let st = crate::safetensors::Safetensors::open(&dir.join("adapter_model.safetensors"))?;
        match st.and_then(|st| Self::read(ctx, &st, &dir, cfg)) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("ocak: the drafting adapter is not used: {e}");
                None
            }
        }
    }

    fn read(ctx: &Arc<VkContext>, st: &crate::safetensors::Safetensors, dir: &Path, cfg: &ModelConfig) -> Result<Self, String> {
        let json = std::fs::read(dir.join("adapter_config.json")).map_err(|e| format!("adapter_config.json: {e}"))?;
        let json: serde_json::Value = serde_json::from_slice(&json).map_err(|e| format!("adapter_config.json: {e}"))?;
        let (Some(alpha), Some(rank)) = (json["lora_alpha"].as_f64(), json["r"].as_u64().filter(|r| (1..=4096).contains(r))) else {
            return Err("adapter_config.json names no scale".into());
        };
        let (ne, na, rank) = (cfg.n_embd, cfg.n_head * cfg.head_dim, rank as usize);
        let scale = (alpha / rank as f64) as f32;
        let upload = |m: &crate::safetensors::Matrix, scale: f32| {
            let vals: Vec<u16> = (0..m.rows * m.cols)
                .map(|i| half::bf16::from_f32(m.at(i / m.cols, i % m.cols) * scale).to_bits())
                .collect();
            let buf = ctx
                .create_device_buffer_from_slice(bytemuck::cast_slice(&vals))
                .map_err(|e| e.to_string())?;
            Ok::<_, String>(WeightBuf {
                buf: Arc::new(buf),
                ty: WType::BF16,
                k: m.cols as u32,
                m: m.rows as u32,
                hadamard: false,
                gdn_v_perm: false,
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let name = |x: &str| format!("base_model.model.encoder.layers.{i}.self_attn.o_proj.lora_{x}.weight");
            let (a, b) = (st.matrix(&name("A"))?, st.matrix(&name("B"))?);
            if (a.rows, a.cols, b.rows, b.cols) != (rank, na, ne, rank) {
                return Err("it belongs to a model of another size".into());
            }
            layers.push((upload(&a, 1.0)?, upload(&b, scale)?));
        }
        let rows = |n: usize| ctx.create_device_buffer((max_verify() * n * 4) as u64).map_err(|e| e.to_string());
        Ok(Self {
            layers,
            mid: rows(rank)?,
            out: rows(ne)?,
        })
    }
}
