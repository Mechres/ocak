//! Cached prompt prefixes on disk.

use super::*;

impl NativeEngine {
    /// Persists all cached KV prefixes into a compressed disk cache.
    /// Whether every KV-writing layer has the same `(n_head_kv, head_dim)`. The disk KV cache stores one
    /// uniform row width per layer, so mixed-geometry models (Gemma 4) cannot use it.
    fn kv_geometry_uniform(&self) -> bool {
        // Sliding-window layers live in a per-sequence ring, not in addressable pages: nothing to persist.
        if self.swa.is_some() {
            return false;
        }
        let mut geom = None;
        for k in &self.cfg.layer_kinds {
            if let crate::config::LayerKind::FullAttn {
                n_head_kv,
                head_dim,
                writes_kv: true,
                ..
            } = *k
            {
                match geom {
                    None => geom = Some((n_head_kv, head_dim)),
                    Some(g) if g != (n_head_kv, head_dim) => return false,
                    _ => {}
                }
            }
        }
        true
    }

    pub fn save_kv_cache(&self, path: &Path) -> Result<usize, EngineError> {
        if self.cfg.is_hybrid || !self.kv_geometry_uniform() {
            return Ok(0);
        }
        let mut cache = KvFileCache::open(path, 512 * 1024 * 1024, &self.kv_cache_id());
        let kv_dim = self.cfg.kv_dim();
        let per_layer = 2 * PAGE_TOKENS * kv_dim;
        let mut page = vec![0f32; per_layer * self.cfg.n_kv_layers];
        let mut saved = 0;
        for (prefix, pid) in self.pager.export_cached() {
            for layer in 0..self.cfg.n_kv_layers {
                self.exec
                    .export_kv_page(layer, pid, kv_dim, &mut page[layer * per_layer..(layer + 1) * per_layer])?;
            }
            if cache.put(&prefix, &page) {
                saved += 1;
            }
        }
        cache.flush().map_err(|e| EngineError::Backend(format!("KV cache write: {e}")))?;
        Ok(saved)
    }

    /// Identity stamped into the disk KV cache: pages are only valid for the same model file, KV layout (format, layer
    /// count, row width) and RoPE frequency factors.
    fn kv_cache_id(&self) -> String {
        let mut id = format!(
            "{}|{}|{}|{}|{}|{}",
            self.model_path.display(),
            self.model_len,
            self.cfg.arch,
            self.kv_format,
            self.cfg.n_kv_layers,
            self.cfg.kv_dim()
        );
        // Only models with frequency factors get the extra field, so existing cache files of other models stay valid.
        if let Some(off) = self.rope_factors {
            id.push_str(&format!("|rope@{off}"));
        }
        id
    }

    /// Restores cached prefix pages beyond what the radix tree already holds for `tokens` (the cache keys of the
    /// prompt: the tokens, or the image-aware keys). Pages are restored in depth order (16, 32, ... tokens) and
    /// inserted as one radix chain, so every page lands under the node for its own token range; restoring stops
    /// at the first missing depth. The file is read once and kept resident; returns the pages restored.
    pub fn load_kv_cache(&mut self, path: &Path, tokens: &[u32]) -> Result<usize, EngineError> {
        if self.cfg.is_hybrid || !self.kv_geometry_uniform() {
            // Hybrid models never reuse KV prefixes (their recurrent state is not cached); mixed-geometry
            // models (Gemma 4) have no uniform page layout to restore into.
            return Ok(0);
        }
        if !self.kv_cache_loaded {
            self.kv_cache_loaded = true;
            let cache = KvFileCache::open(path, 512 * 1024 * 1024, &self.kv_cache_id());
            eprintln!("ocak: KV cache {} entries from {}", cache.len(), path.display());
            self.kv_file = Some(cache);
        }
        if self.kv_file.as_ref().is_none_or(|c| c.is_empty()) {
            return Ok(0);
        }
        let kv_dim = self.cfg.kv_dim();
        let per_layer = 2 * PAGE_TOKENS * kv_dim;
        let mut page = vec![0f32; per_layer * self.cfg.n_kv_layers];
        // Leave the last token to the forward pass (it needs logits), like prefix matching does.
        let max_depth = tokens.len().saturating_sub(1) / PAGE_TOKENS;
        // Pages the radix tree already has (these hold a reference, so allocation never evicts them).
        let pm = self.pager.match_prefix(&tokens[..max_depth * PAGE_TOKENS]);
        let have = pm.pages.len();
        let mut chain = pm.pages;
        let mut result = Ok(());
        for depth in have + 1..=max_depth {
            let hit = self
                .kv_file
                .as_ref()
                .is_some_and(|c| c.get(&tokens[..depth * PAGE_TOKENS], &mut page));
            if !hit {
                break;
            }
            let Some(pid) = self.pager.alloc_page() else { break };
            chain.push(pid);
            for layer in 0..self.cfg.n_kv_layers {
                if let Err(e) = self
                    .exec
                    .import_kv_page(layer, pid, kv_dim, &page[layer * per_layer..(layer + 1) * per_layer])
                {
                    result = Err(e);
                    break;
                }
            }
            if result.is_err() {
                chain.pop();
                self.pager.release(&[pid]);
                break;
            }
        }
        let restored = chain.len() - have;
        if restored > 0 {
            self.pager.insert_prefix(&tokens[..chain.len() * PAGE_TOKENS], &chain);
        }
        self.pager.release(&chain);
        result.map(|_| restored)
    }
}
