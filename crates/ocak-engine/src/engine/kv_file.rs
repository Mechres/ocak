//! Cached prompt prefixes on disk.

use super::prefix::{park_min, resume_len};
use super::seq_file::{self, Kind, LoadError, SeqFile};
use super::*;
use crate::swa_pool::{resume_at, ring_holds_window, SwaLeases, SwaPlan};
use std::io::{Read, Write};

/// A conversation from this many tokens on replaces the saved one even if that is longer: it is a conversation of its own,
/// not an agent's title or summary call.
const REPLACES_ANY: usize = 4096;

const OTHER_KIND: &str = "it holds another kind of conversation";
const TOO_LONG: &str = "it is longer than the context";

/// Stands for the model in the path of the file.
const MODEL: &str = "{model}";

/// The file that `path` means for the model at `model` (its canonical path): `{model}` becomes the name of the model file
/// (at most 64 characters, `_` for all but letters, digits, `-` and `_`, so that Windows takes it) and the CRC-32 of its
/// path, which tells models of the same name apart. A path without `{model}` stays as it is.
pub(super) fn path_for(path: &Path, model: &Path) -> PathBuf {
    let Some(text) = path.to_str().filter(|p| p.contains(MODEL)) else {
        return path.to_path_buf();
    };
    let clean = |c: char| if c.is_alphanumeric() || c == '-' { c } else { '_' };
    let name: String = model
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .chars()
        .take(64)
        .map(clean)
        .collect();
    let hash = crc32fast::hash(model.display().to_string().as_bytes());
    text.replace(MODEL, &format!("{name}-{hash:08x}")).into()
}

impl NativeEngine {
    /// Persists all cached KV prefixes into a compressed disk cache.
    /// Whether every KV-writing layer has the same `(n_head_kv, head_dim)`. The disk KV cache stores one
    /// uniform row width per layer, so mixed-geometry models (Gemma 4) cannot use it.
    fn kv_geometry_uniform(&self) -> bool {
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

    pub fn save_kv_cache(&mut self, path: &Path) -> Result<usize, EngineError> {
        if self.cfg.is_hybrid {
            return self.save_sequence(path).map(|()| 0);
        }
        if self.swa.is_some() {
            return self.save_ring_sequence(path).map(|()| 0);
        }
        if !self.kv_geometry_uniform() {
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
        if self.cfg.is_hybrid {
            // Hybrid models never reuse KV pages (their recurrent state is not cached), at most the last conversation.
            self.restore_sequence(path, tokens);
            return Ok(0);
        }
        if self.swa.is_some() {
            // Sliding-window layers live in a per-sequence ring, not in addressable pages: at most the last conversation.
            self.restore_ring_sequence(path, tokens);
            return Ok(0);
        }
        if !self.kv_geometry_uniform() {
            // Mixed-geometry models (Gemma 4) have no uniform page layout to restore into.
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

    /// Identity of a saved conversation: `kv_cache_id`, whose format field is that of the paged KV only, the date of the
    /// model file (another one may take its name and have its size), and the layout the executor's own KV has
    /// (`OCAK_KV_QUANT`, the size of a sliding-window ring).
    fn sequence_id(&self) -> String {
        let since_1970 = self.model_time.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        let mut id = format!("{}|{}", self.kv_cache_id(), since_1970.map_or(0, |d| d.as_nanos()));
        #[cfg(feature = "vulkan")]
        id.push_str(&format!("|{:?}", ocak_vk::kv_mode()));
        if let Some((plan, _)) = &self.swa {
            id.push_str(&format!("|swa{}/{}", plan.window, plan.ring_pages));
        }
        id
    }

    /// Whether the executor can write its sequence to disk and read it back.
    fn sequence_on_disk(&self) -> bool {
        self.exec.save_sequence(None, 0, &mut std::io::sink()).unwrap_or(false)
    }

    /// Writes the longest conversation (tokens, turn-start snapshot, executor state), the live one or one parked in host
    /// memory, to `path`, if it is worth keeping and not the one read from there. A failed request leaves no live
    /// conversation (`linear_cached` is empty).
    fn save_sequence(&self, path: &Path) -> Result<(), EngineError> {
        // A restore gives every position the place of a text token: conversations with images, whose keys lie above the
        // vocabulary (`image_cache_keys`), are not written.
        let text = |t: &[u32]| t.iter().all(|&k| (k as usize) < self.cfg.n_vocab);
        let parked = self.parked.iter().map(|p| (Some(p.id), &p.tokens, &p.snap));
        let all = parked.chain([(None, &self.linear_cached, &self.linear_snap)]);
        // The last of equally long ones: the live one.
        let Some((parked, tokens, snap)) = all.filter(|(_, t, _)| text(t)).max_by_key(|(_, t, _)| t.len()) else {
            return Ok(());
        };
        let snap = snap.as_ref().filter(|(t, _)| tokens.starts_with(t));
        let snap = snap.map(|(t, blob)| (t.len(), blob.as_slice()));
        if tokens.is_empty() || tokens.len() < park_min(&self.cfg.arch) || !self.sequence_on_disk() {
            return Ok(());
        }
        let snap_len = snap.map_or(0, |(n, _)| n);
        if self.seq_on_disk.as_ref().is_some_and(|(t, n)| t == tokens && *n == snap_len) {
            return Ok(());
        }
        let id = self.sequence_id();
        if !self.seq_damaged && keeps_saved(path, &id, tokens.len()) {
            return Ok(());
        }
        // The recurrent state is only good at the end of its sequence.
        if let Some(n) = self.exec.sequence_len(parked).filter(|&n| n != tokens.len()) {
            let why = format!("the model holds {n} tokens of a conversation of {}", tokens.len());
            return Err(EngineError::Backend(why));
        }
        let t0 = Instant::now();
        let size = seq_file::write(path, &id, Kind::Linear, tokens, snap, |w| {
            self.exec.save_sequence(parked, tokens.len(), w)
        })?;
        if let Some(size) = size {
            log_saved(tokens.len(), size, t0);
        }
        Ok(())
    }

    /// `save_sequence` for a sliding-window model: writes the longest finished conversation that a prompt could resume.
    fn save_ring_sequence(&mut self, path: &Path) -> Result<(), EngineError> {
        let id = self.sequence_id();
        let min = park_min(&self.cfg.arch);
        let Some((plan, leases)) = &self.swa else { return Ok(()) };
        if !self.exec.save_ring_sequence(&[], 0, &mut std::io::sink())? {
            return Ok(());
        }
        let on_disk = self.seq_on_disk.as_ref().map(|(t, _)| t.as_slice());
        let t0 = Instant::now();
        let (exec, file) = (&self.exec, (path, id.as_str(), self.seq_damaged));
        let saved = save_ring(file, (plan, leases), &mut self.pager, min, on_disk, |pages, lease, w| {
            exec.save_ring_sequence(pages, lease, w)
        })?;
        if let Some((n, size)) = saved {
            log_saved(n, size, t0);
        }
        Ok(())
    }

    /// `restore_sequence` for a sliding-window model: the conversation comes back as cached pages and a retained ring, which
    /// `swa_begin` then adopts as if it had never left.
    fn restore_ring_sequence(&mut self, path: &Path, tokens: &[u32]) {
        if self.kv_cache_loaded || !self.exec.save_ring_sequence(&[], 0, &mut std::io::sink()).unwrap_or(false) {
            return;
        }
        let id = self.sequence_id();
        let Some((plan, leases)) = &mut self.swa else { return };
        let t0 = Instant::now();
        let exec = &mut self.exec;
        let r = restore_ring(path, &id, (plan, leases), &mut self.pager, tokens, |pages, lease, r| {
            exec.load_ring_sequence(pages, lease, r)
        });
        self.kv_cache_loaded = !matches!(r, Err(Refused::NotNow | Refused::Busy(_)));
        match r {
            Ok(Some(held)) => {
                log_restored(held.len(), t0);
                self.seq_on_disk = Some((held, 0));
            }
            Ok(None) | Err(Refused::NotNow) => {}
            Err(Refused::Busy(why)) => log_ignored(path, why),
            Err(Refused::Unusable(why)) => log_ignored(path, &why),
            Err(Refused::Load(LoadError::State(e))) => log_ignored(path, &e.to_string()),
            Err(Refused::Load(LoadError::Damaged(why))) => {
                self.seq_damaged = true;
                log_ignored(path, &why);
            }
        }
    }

    /// Brings the conversation at `path` back into the working state when `tokens` continue it, so `match_prefix_for_prompt`
    /// then resumes from it as from a live one. Until a prompt does, or the file proves unusable, every prompt looks at its
    /// tokens (4 bytes each; the rest is not read): an agent's title request may come before the conversation's next turn.
    /// A file that cannot be used is ignored with a message; the prompt is then evaluated from its start.
    fn restore_sequence(&mut self, path: &Path, tokens: &[u32]) {
        // A pending prompt owns the working state.
        if self.kv_cache_loaded || self.hybrid_pending || !self.sequence_on_disk() {
            return;
        }
        let ignored = |why: String| log_ignored(path, &why);
        let file = match SeqFile::open(path, &self.sequence_id()) {
            Ok(Some(f)) if f.kind == Kind::Linear => f,
            Ok(Some(_)) => {
                self.kv_cache_loaded = true;
                return ignored(OTHER_KIND.into());
            }
            r => {
                self.kv_cache_loaded = true;
                return r.err().map_or((), ignored);
            }
        };
        let limit = tokens.len().saturating_sub(1);
        let len = file.tokens.len();
        // A good file, which a larger context can use again: `seq_damaged` would let a short conversation replace it.
        if len > self.max_ctx {
            self.kv_cache_loaded = true;
            return ignored(TOO_LONG.into());
        }
        let saved = file.tokens.clone();
        let mut snap = (file.snap_len > 0).then(|| (saved[..file.snap_len].to_vec(), Vec::new()));
        let parked = self
            .parked
            .iter()
            .filter(|p| !p.slot)
            .map(|p| resume_len(&p.tokens, p.snap.as_ref(), tokens, limit))
            .max();
        let live = resume_len(&self.linear_cached, self.linear_snap.as_ref(), tokens, limit);
        // `match_prefix_for_prompt` does as well with what is in memory.
        if resume_len(&saved, snap.as_ref(), tokens, limit) <= live.max(parked.unwrap_or(0)) {
            return;
        }
        self.kv_cache_loaded = true;
        let t0 = Instant::now();
        // The working state is overwritten from here on: nothing may resume from it unless all of the file was good.
        let r = self.park_live();
        self.linear_cached.clear();
        self.linear_snap = None;
        self.linear_snaps.clear();
        if let Err(e) = r {
            return ignored(e.to_string());
        }
        let snap_len = file.snap_len;
        let state = file.load(|r| self.exec.load_sequence(len, r)).and_then(|blob| {
            // The turn-start state may only be used by a later prompt, but all of the file is good or none of it.
            if snap_len > 0 && !self.exec.linear_state_fits(&blob, snap_len) {
                return Err("its state does not fit this model".to_string().into());
            }
            Ok(blob)
        });
        match state {
            Ok(blob) => {
                log_restored(len, t0);
                if let Some(s) = &mut snap {
                    s.1 = blob;
                }
                self.seq_on_disk = Some((saved.clone(), snap.as_ref().map_or(0, |s| s.0.len())));
                self.linear_cached = saved;
                self.linear_snap = snap;
            }
            Err(LoadError::State(e)) => ignored(e.to_string()),
            Err(LoadError::Damaged(why)) => {
                self.seq_damaged = true;
                ignored(why)
            }
        }
    }
}

fn log_saved(tokens: usize, bytes: u64, t0: Instant) {
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("ocak: saved the {tokens}-token conversation ({} MiB in {secs:.1} s)", bytes >> 20);
}

fn log_restored(tokens: usize, t0: Instant) {
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("ocak: restored a {tokens}-token conversation from disk in {secs:.1} s");
}

fn log_ignored(path: &Path, why: &str) {
    eprintln!("ocak: ignoring the conversation in {}: {why}", path.display());
}

/// Whether the conversation that the file at `path` holds for this model stays there, instead of one of `n` tokens.
fn keeps_saved(path: &Path, id: &str, n: usize) -> bool {
    if n >= REPLACES_ANY {
        return false;
    }
    let saved = SeqFile::open(path, id).ok().flatten().map_or(0, |f| f.tokens.len());
    if saved > n {
        eprintln!("ocak: keeping the saved {saved}-token conversation, the last one has {n} tokens");
    }
    saved > n
}

/// Writes the longest finished sequence of at least `min` tokens that a prompt could resume, the last of equally long ones:
/// its whole pages in the radix tree and its ring, which `state` writes for (pages, lease). `file` is the path, the identity
/// and whether what is there proved damaged. Returns the tokens and the file's size; `None` when there is no such sequence,
/// it is `on_disk` already or the file keeps a longer one (`keeps_saved`).
fn save_ring(
    (path, id, damaged): (&Path, &str, bool),
    (plan, leases): (&SwaPlan, &SwaLeases),
    pager: &mut RadixPager,
    min: usize,
    on_disk: Option<&[u32]>,
    state: impl FnOnce(&[u32], usize, &mut dyn Write) -> Result<bool, EngineError>,
) -> Result<Option<(usize, u64)>, EngineError> {
    let mut best: Option<(&[u32], Vec<u32>, usize, usize)> = None; // tokens, pages, lease, written
    for (lease, held, written) in leases.retained().filter(|(_, held, _)| held.len() >= min) {
        // The tree holds whole pages, and fewer of them when it had to give some up: a prompt resumes at such a page.
        let pm = pager.match_prefix(held);
        let tokens = &held[..pm.matched_tokens];
        let longer = best.as_ref().is_none_or(|b| tokens.len() > b.0.len());
        if longer && ring_holds_window(plan, written, tokens.len()) {
            if let Some((_, pages, ..)) = best.replace((tokens, pm.pages, lease, written)) {
                pager.release(&pages);
            }
        } else {
            pager.release(&pm.pages);
        }
    }
    let Some((tokens, pages, lease, written)) = best else {
        return Ok(None);
    };
    let size = if on_disk == Some(tokens) || (!damaged && keeps_saved(path, id, tokens.len())) {
        Ok(None)
    } else {
        seq_file::write(path, id, Kind::Ring { written }, tokens, None, |w| state(&pages, lease, w))
    };
    pager.release(&pages);
    Ok(size?.map(|n| (tokens.len(), n)))
}

/// Why `restore_ring` brought nothing back.
#[derive(Debug)]
enum Refused {
    /// The prompt does not continue the conversation, or gets as far with what is in memory: a later one may need it.
    NotNow,
    /// There is no room beside the running requests; a later prompt may find some.
    Busy(&'static str),
    /// The file is of no use to this model.
    Unusable(String),
    /// Its state was not loaded.
    Load(LoadError),
}

impl From<String> for Refused {
    fn from(why: String) -> Self {
        Self::Unusable(why)
    }
}

/// Brings the conversation at `path` back when `prompt` can resume in it (`resume_at`, the rule of a ring in memory) and
/// further than in memory: new pages in the radix tree and a retained ring, which `state` fills for (pages, lease). Returns
/// its tokens, `None` without a file. After an `Err` nothing of it can be reused.
fn restore_ring(
    path: &Path,
    id: &str,
    (plan, leases): (&SwaPlan, &mut SwaLeases),
    pager: &mut RadixPager,
    prompt: &[u32],
    state: impl FnOnce(&[u32], usize, &mut dyn Read) -> Result<bool, EngineError>,
) -> Result<Option<Vec<u32>>, Refused> {
    let Some(file) = SeqFile::open(path, id)? else { return Ok(None) };
    let Kind::Ring { written } = file.kind else {
        return Err(OTHER_KIND.to_string().into());
    };
    let tokens = file.tokens.clone();
    let n_pages = tokens.len() / PAGE_TOKENS;
    if !tokens.len().is_multiple_of(PAGE_TOKENS) {
        return Err("its header is damaged".to_string().into());
    }
    if n_pages > pager.capacity() {
        return Err(TOO_LONG.to_string().into());
    }
    let Some(from_file) = resume_at(plan, &tokens, written, prompt, n_pages) else {
        return Err(Refused::NotNow);
    };
    let pm = pager.match_prefix(prompt);
    pager.release(&pm.pages);
    if leases.resume(plan, prompt, pm.pages.len()).is_some_and(|k| k >= from_file) {
        return Err(Refused::NotNow);
    }
    let mut pages = Vec::with_capacity(n_pages);
    while pages.len() < n_pages {
        let Some(p) = pager.alloc_page() else {
            pager.release(&pages);
            return Err(Refused::Busy("too few KV pages are free"));
        };
        pages.push(p);
    }
    let Some(lease) = leases.acquire() else {
        pager.release(&pages);
        return Err(Refused::Busy("every sliding-window ring is in use"));
    };
    let loaded = file.load(|r| state(&pages, lease, r));
    // Only a file that was good to its end gets into the tree; released otherwise, its pages and ring are free again.
    if loaded.is_ok() {
        pager.insert_prefix(&tokens, &pages);
        leases.retain_written(lease, tokens.clone(), written);
    } else {
        leases.release(lease);
    }
    pager.release(&pages);
    loaded.map(|_| Some(tokens)).map_err(Refused::Load)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// The working state, the parked ones, how often a state was written and how often read.
    #[derive(Default)]
    struct States {
        live: Vec<u8>,
        parked: Vec<Vec<u8>>,
        saves: usize,
        loads: usize,
        /// What `sequence_len` tells.
        len: Option<usize>,
    }

    /// An executor whose sequences are byte strings.
    struct Fake(Arc<Mutex<States>>);

    impl Executor for Fake {
        fn name(&self) -> String {
            "fake".into()
        }
        fn forward(&mut self, _: u32, _: usize, _: &[u32], _: Out) -> Result<(), EngineError> {
            unreachable!()
        }
        fn logits(&self) -> &[f32] {
            &[]
        }
        fn hidden(&self) -> &[f32] {
            &[]
        }
        fn supports_hybrid_slots(&self) -> bool {
            true
        }
        fn park_sequence(&mut self, id: usize, _: usize) -> Result<bool, EngineError> {
            let mut s = self.0.lock().unwrap();
            assert_eq!(s.parked.len(), id);
            let live = s.live.clone();
            s.parked.push(live);
            Ok(true)
        }
        fn save_sequence(&self, parked: Option<usize>, len: usize, out: &mut dyn std::io::Write) -> Result<bool, EngineError> {
            if len > 0 {
                let mut s = self.0.lock().unwrap();
                s.saves += 1;
                out.write_all(parked.map_or(&s.live, |id| &s.parked[id])).unwrap();
            }
            Ok(true)
        }
        fn load_sequence(&mut self, _: usize, from: &mut dyn std::io::Read) -> Result<bool, EngineError> {
            let mut s = self.0.lock().unwrap();
            s.loads += 1;
            s.live.clear();
            from.read_to_end(&mut s.live).map_err(|e| EngineError::Backend(e.to_string()))?;
            Ok(true)
        }
        fn sequence_len(&self, _: Option<usize>) -> Option<usize> {
            self.0.lock().unwrap().len
        }
        fn save_ring_sequence(&self, pages: &[u32], _: usize, out: &mut dyn std::io::Write) -> Result<bool, EngineError> {
            self.save_sequence(None, pages.len(), out)
        }
        fn load_ring_sequence(&mut self, pages: &[u32], _: usize, from: &mut dyn std::io::Read) -> Result<bool, EngineError> {
            self.load_sequence(pages.len(), from)
        }
    }

    struct Dir(PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    impl Dir {
        fn new(name: &str) -> Self {
            let d = std::env::temp_dir().join(format!("ocak-kv-file-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("model.gguf"), tiny_model()).unwrap();
            Self(d)
        }
        fn model(&self) -> PathBuf {
            self.0.join("model.gguf")
        }
        fn file(&self) -> PathBuf {
            self.0.join("conversation.bin")
        }
        /// The model as after a load, with the `Fake` executor.
        fn load(&self) -> (NativeEngine, Arc<Mutex<States>>) {
            let opts = EngineOptions {
                backend: BackendKind::CpuAvx2,
                max_ctx: 64,
                kv_pages: 8,
            };
            let mut e = NativeEngine::load(self.model(), opts).unwrap();
            let states = Arc::new(Mutex::new(States::default()));
            e.exec = Box::new(Fake(Arc::clone(&states)));
            e.cfg.n_vocab = 100_000;
            e.max_ctx = 100_000;
            (e, states)
        }
        /// The same for a sliding-window model.
        fn load_ring(&self) -> (NativeEngine, Arc<Mutex<States>>) {
            let (mut e, s) = self.load();
            let plan = SwaPlan {
                window: 2048,
                chunk: 512,
                ring_pages: 162,
                n_leases: 2,
                layer_swa: vec![true],
            };
            e.pager = RadixPager::new(1000);
            e.swa = Some((plan, SwaLeases::new(2)));
            (e, s)
        }
        /// Tokens in the file.
        fn saved(&self, e: &NativeEngine) -> usize {
            SeqFile::open(&self.file(), &e.sequence_id()).unwrap().unwrap().tokens.len()
        }
    }

    /// A one-layer llama.
    fn tiny_model() -> Vec<u8> {
        fn string(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        }
        let ints = [
            ("block_count", 1u32),
            ("context_length", 64),
            ("embedding_length", 8),
            ("feed_forward_length", 8),
            ("attention.head_count", 1),
        ];
        let tensors: [(&str, &[u64]); 12] = [
            ("token_embd.weight", &[8, 8]),
            ("output_norm.weight", &[8]),
            ("output.weight", &[8, 8]),
            ("blk.0.attn_norm.weight", &[8]),
            ("blk.0.attn_q.weight", &[8, 8]),
            ("blk.0.attn_k.weight", &[8, 8]),
            ("blk.0.attn_v.weight", &[8, 8]),
            ("blk.0.attn_output.weight", &[8, 8]),
            ("blk.0.ffn_norm.weight", &[8]),
            ("blk.0.ffn_gate.weight", &[8, 8]),
            ("blk.0.ffn_up.weight", &[8, 8]),
            ("blk.0.ffn_down.weight", &[8, 8]),
        ];
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((ints.len() as u64 + 5).to_le_bytes());
        for (k, v) in [("general.architecture", "llama"), ("tokenizer.ggml.model", "llama")] {
            string(&mut b, k);
            b.extend(8u32.to_le_bytes());
            string(&mut b, v);
        }
        for (k, v) in ints {
            string(&mut b, &format!("llama.{k}"));
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
        string(&mut b, "llama.attention.layer_norm_rms_epsilon");
        b.extend(6u32.to_le_bytes());
        b.extend(1e-5f32.to_le_bytes());
        for (k, ty) in [("tokens", 8u32), ("scores", 6)] {
            string(&mut b, &format!("tokenizer.ggml.{k}"));
            b.extend(9u32.to_le_bytes());
            b.extend(ty.to_le_bytes());
            b.extend(8u64.to_le_bytes());
            for t in ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"] {
                match ty {
                    8 => string(&mut b, t),
                    _ => b.extend(0f32.to_le_bytes()),
                }
            }
        }
        let mut at = 0u64;
        for (name, ne) in tensors {
            string(&mut b, name);
            b.extend((ne.len() as u32).to_le_bytes());
            ne.iter().for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(0u32.to_le_bytes());
            b.extend(at.to_le_bytes());
            at += ne.iter().product::<u64>() * 4; // a multiple of 32
        }
        b.resize(b.len().next_multiple_of(32) + at as usize, 0);
        b
    }

    /// `n` tokens that no conversation of another `first` begins with.
    fn conversation(first: u32, n: u32) -> Vec<u32> {
        (first..first + n).collect()
    }

    fn next_turn(c: &[u32]) -> Vec<u32> {
        [c, &[7, 7, 7]].concat()
    }

    /// Leaves a finished conversation in a sliding-window model: cached pages and a retained ring.
    fn finish_ring(e: &mut NativeEngine, tokens: &[u32]) {
        let pages: Vec<u32> = (0..tokens.len() / PAGE_TOKENS).map(|_| e.pager.alloc_page().unwrap()).collect();
        e.pager.insert_prefix(tokens, &pages);
        e.pager.release(&pages);
        let leases = &mut e.swa.as_mut().unwrap().1;
        let lease = leases.acquire().unwrap();
        leases.retain(lease, tokens.to_vec());
    }

    fn restore(e: &mut NativeEngine, d: &Dir, prompt: &[u32]) {
        e.restore_sequence(&d.file(), prompt);
    }

    #[test]
    fn seq_file_path_names_the_model() {
        let p = |path: &str, model: &str| path_for(Path::new(path), Path::new(model)).to_str().unwrap().to_owned();
        for path in ["kv/conversation.bin", "C:\\k v\\last.kv", "{Model}.kv", "model/{}.kv", "été.kv"] {
            assert_eq!(p(path, "/m/Muse-1.5-IQ3_S.gguf"), path, "no {{model}} in it");
        }
        let muse = p("{model}", "/m/Muse-1.5-IQ3_S.gguf");
        let hash = muse.strip_prefix("Muse-1_5-IQ3_S-").expect("the model's name");
        assert!(hash.len() == 8 && hash.chars().all(|c| c.is_ascii_hexdigit()), "{muse}");
        assert_eq!(p("kv/{model}/{model}.kv", "/m/Muse-1.5-IQ3_S.gguf"), format!("kv/{muse}/{muse}.kv"));
        // The same name elsewhere, and one that only looks the same once cleaned.
        assert_ne!(p("{model}", "/n/Muse-1.5-IQ3_S.gguf"), muse);
        assert_ne!(p("{model}", "/m/Muse-1_5-IQ3_S.gguf"), muse);
        // What Windows refuses: some characters, device names, a dot or space at the end, names over 255 characters.
        let long = "x".repeat(300);
        for (stem, want) in [
            ("a<b>c:d\"e|f?g*h\ti", "a_b_c_d_e_f_g_h_i"),
            ("NUL.q4", "NUL_q4"),
            ("end. ", "end__"),
            (long.as_str(), &long[..64]),
        ] {
            let got = p("{model}", &format!("/m/{stem}.gguf"));
            assert_eq!(&got[..got.len() - 9], want);
        }
    }

    #[test]
    fn seq_file_of_each_model() {
        // The same file name in two directories: two models, which take turns with one setting.
        let (a, b) = (Dir::new("model-a"), Dir::new("model-b"));
        let load = |d: &Dir, path: PathBuf| {
            let (mut e, s) = d.load();
            e.set_kv_cache_file(Some(path));
            let file = e.kv_cache_path.clone().unwrap();
            (e, s, file)
        };
        let setting = || a.0.join("{model}.kv");
        let save = |d: &Dir, c: &[u32]| {
            let (mut e, _, file) = load(d, setting());
            e.linear_cached = c.to_vec();
            e.save_sequence(&file).unwrap();
            file
        };
        let (one, two) = (conversation(10, 5000), conversation(20_000, 6000));
        let (file_a, file_b) = (save(&a, &one), save(&b, &two));
        assert_ne!(file_a, file_b);
        for (d, file, c) in [(&a, &file_a, &one), (&b, &file_b, &two)] {
            let (mut e, s, again) = load(d, setting());
            assert_eq!(&again, file, "the same model finds its own");
            let prompt = next_turn(c);
            e.restore_sequence(file, &prompt);
            assert_eq!((s.lock().unwrap().loads, &e.linear_cached), (1, c));
        }
        let before = std::fs::read(&file_b).unwrap();
        assert_eq!(save(&a, &conversation(40_000, 7000)), file_a);
        assert!(std::fs::read(&file_b).unwrap() == before, "the other model's file stays");
        // A path without the model's name is the same for both.
        assert_eq!((load(&a, a.file()).2, load(&b, a.file()).2), (a.file(), a.file()));
    }

    #[test]
    fn seq_file_waits_for_its_conversation() {
        let d = Dir::new("waits");
        let (big, title) = (conversation(10, 5000), conversation(90_000, 300));
        let (mut e, s) = d.load();
        s.lock().unwrap().live = b"big".to_vec();
        e.linear_cached = big.clone();
        e.linear_snap = Some((big[..4000].to_vec(), b"turn".to_vec()));
        e.save_sequence(&d.file()).unwrap();

        // An agent's title request comes first, then the conversation's next turn.
        let (mut e, s) = d.load();
        restore(&mut e, &d, &next_turn(&title));
        assert!(e.linear_cached.is_empty() && !e.kv_cache_loaded);
        assert_eq!(s.lock().unwrap().loads, 0, "only the tokens were read");
        s.lock().unwrap().live = b"title".to_vec();
        e.linear_cached = title.clone();
        restore(&mut e, &d, &next_turn(&title));
        assert_eq!((s.lock().unwrap().loads, &e.linear_cached), (0, &title));
        // Nor does the conversation with another date in its system message use the file up.
        let mut dated = next_turn(&big);
        dated[20] = 8;
        restore(&mut e, &d, &dated);
        assert_eq!((s.lock().unwrap().loads, e.kv_cache_loaded), (0, false));
        restore(&mut e, &d, &next_turn(&big));
        assert_eq!((s.lock().unwrap().loads, &e.linear_cached), (1, &big));
        assert_eq!(s.lock().unwrap().live, b"big");
        assert_eq!(e.linear_snap, Some((big[..4000].to_vec(), b"turn".to_vec())));
        assert_eq!((e.parked.len(), &e.parked[0].tokens), (1, &title), "what was live is parked");
        // It is in the file already, and once is enough.
        e.save_sequence(&d.file()).unwrap();
        assert_eq!(s.lock().unwrap().saves, 0);
        e.linear_cached.clear();
        e.linear_snap = None;
        restore(&mut e, &d, &next_turn(&big));
        assert_eq!(s.lock().unwrap().loads, 1);

        // Another reply to the last question resumes at the turn's start.
        let (mut e, s) = d.load();
        restore(&mut e, &d, &next_turn(&big[..4000]));
        assert_eq!((s.lock().unwrap().loads, e.linear_cached.len()), (1, 5000));

        // A prompt under evaluation keeps the working state.
        let (mut e, s) = d.load();
        e.hybrid_pending = true;
        restore(&mut e, &d, &next_turn(&big));
        assert!(s.lock().unwrap().loads == 0 && !e.kv_cache_loaded);
    }

    /// The states of `OCAK_LINEAR_SNAPS` go with the caches they were taken from, also when the file proves damaged halfway.
    #[test]
    fn seq_file_drops_the_states_of_what_was_live() {
        let d = Dir::new("snaps");
        let (big, other) = (conversation(10, 5000), conversation(90_000, 300));
        let (mut e, _) = d.load();
        e.linear_cached = big.clone();
        e.save_sequence(&d.file()).unwrap();
        // The other conversation with a changed message: its state at 100 still comes before the change.
        let mut changed = other.clone();
        changed[200] = 7;
        for damaged in [false, true] {
            if damaged {
                let mut b = std::fs::read(d.file()).unwrap();
                *b.last_mut().unwrap() ^= 1;
                std::fs::write(d.file(), b).unwrap();
            }
            let (mut e, s) = d.load();
            e.linear_cached = other.clone();
            e.linear_snaps = LinearSnaps::new(5);
            e.linear_snaps.add(&other, 100, false, vec![1]);
            assert_eq!(e.linear_snaps.resume_at(&changed, 299), Some(100));
            restore(&mut e, &d, &next_turn(&big));
            assert_eq!((s.lock().unwrap().loads, e.seq_damaged), (1, damaged));
            assert_eq!(e.linear_snaps.resume_at(&changed, 299), None);
            assert_eq!(e.parked[0].marks.resume_at(&changed, 299), Some(100), "parked with its own");
        }
    }

    #[test]
    fn seq_file_without_a_usable_file_is_read_once() {
        let d = Dir::new("unusable");
        let big = conversation(10, 5000);
        let (mut e, _) = d.load();
        restore(&mut e, &d, &next_turn(&big));
        assert!(e.kv_cache_loaded, "no file");
        e.linear_cached = big.clone();
        e.save_sequence(&d.file()).unwrap();

        // The same name and size, another date: another model.
        let t = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        let f = std::fs::File::options().write(true).open(d.model()).unwrap();
        f.set_modified(t).unwrap();
        drop(f);
        let (mut e, s) = d.load();
        restore(&mut e, &d, &next_turn(&big));
        assert!(e.kv_cache_loaded && e.linear_cached.is_empty());
        assert_eq!(s.lock().unwrap().loads, 0);
        // Its own conversation then takes the file, however short.
        e.linear_cached = conversation(50, 300);
        e.save_sequence(&d.file()).unwrap();
        assert_eq!(d.saved(&e), 300);
    }

    /// The same for a sliding-window model, whose conversations are cached pages and retained rings.
    #[test]
    fn seq_file_of_a_ring_waits_for_its_conversation() {
        let d = Dir::new("ring");
        let (big, title) = (conversation(10, 4992), conversation(90_000, 320));
        let (mut e, s) = d.load_ring();
        s.lock().unwrap().live = b"big".to_vec();
        finish_ring(&mut e, &big);
        finish_ring(&mut e, &title);
        e.save_kv_cache(&d.file()).unwrap();
        assert_eq!(d.saved(&e), 4992);

        let (mut e, s) = d.load_ring();
        e.load_kv_cache(&d.file(), &next_turn(&title)).unwrap();
        assert_eq!((s.lock().unwrap().loads, e.kv_cache_loaded), (0, false));
        let mut dated = next_turn(&big);
        dated[20] = 8;
        e.load_kv_cache(&d.file(), &dated).unwrap();
        assert_eq!(
            (s.lock().unwrap().loads, e.kv_cache_loaded),
            (0, false),
            "another date in the system message"
        );
        finish_ring(&mut e, &title);
        // An unload now keeps the file.
        e.save_kv_cache(&d.file()).unwrap();
        assert_eq!((s.lock().unwrap().saves, d.saved(&e)), (0, 4992));
        e.load_kv_cache(&d.file(), &next_turn(&big)).unwrap();
        assert_eq!((s.lock().unwrap().loads, e.kv_cache_loaded), (1, true));
        assert_eq!(s.lock().unwrap().live, b"big");
        e.save_kv_cache(&d.file()).unwrap();
        assert_eq!(s.lock().unwrap().saves, 0, "it is in the file already");

        // A damaged file is read once and gives way to any conversation.
        let mut b = std::fs::read(d.file()).unwrap();
        let at = b.len() - 13;
        b[at] ^= 1;
        std::fs::write(d.file(), b).unwrap();
        let (mut e, _) = d.load_ring();
        e.load_kv_cache(&d.file(), &next_turn(&big)).unwrap();
        assert!(e.kv_cache_loaded && e.seq_damaged);
        assert_eq!(e.swa.as_ref().unwrap().1.n_retained(), 0);
        finish_ring(&mut e, &title);
        e.save_kv_cache(&d.file()).unwrap();
        assert_eq!(d.saved(&e), 320);
    }

    /// A file of another format, such as a later version or the KV pages of another model: the prompt is read from its start,
    /// and the file stays as it is until there is a conversation to write.
    #[test]
    fn seq_file_of_another_format_stays_until_a_save() {
        let d = Dir::new("format");
        let big = conversation(10, 4992);
        for ring in [false, true] {
            let load = || {
                let (mut e, s) = if ring { d.load_ring() } else { d.load() };
                e.cfg.is_hybrid = !ring;
                (e, s)
            };
            let finish = |e: &mut NativeEngine, tokens: &[u32]| match ring {
                true => finish_ring(e, tokens),
                false => e.linear_cached = tokens.to_vec(),
            };
            let _ = std::fs::remove_file(d.file());
            let (mut e, _) = load();
            finish(&mut e, &big);
            e.save_kv_cache(&d.file()).unwrap();
            assert_eq!(d.saved(&e), 4992);
            let mut version_2 = std::fs::read(d.file()).unwrap();
            version_2[8] = 2;
            let pages = b"OCAKKV02 and the pages of another model".to_vec();
            for other in [version_2, pages, vec![0xff; 5000], b"OCAK".to_vec(), Vec::new()] {
                std::fs::write(d.file(), &other).unwrap();
                let (mut e, s) = load();
                for prompt in [next_turn(&big), conversation(50, 300)] {
                    assert_eq!(e.load_kv_cache(&d.file(), &prompt).unwrap(), 0);
                }
                assert!(e.kv_cache_loaded && e.linear_cached.is_empty());
                assert_eq!(e.pager.cached_pages(), 0);
                // There is no conversation to write.
                e.save_kv_cache(&d.file()).unwrap();
                assert!(std::fs::read(d.file()).unwrap() == other, "the file has changed");
                let States { saves, loads, .. } = *s.lock().unwrap();
                assert_eq!((saves, loads), (0, 0));
                // The first one takes its place, however short.
                finish(&mut e, &conversation(50, 320));
                e.save_kv_cache(&d.file()).unwrap();
                assert_eq!(d.saved(&e), 320);
            }
        }
    }

    #[test]
    fn seq_file_keeps_the_longest_conversation() {
        let d = Dir::new("longest");
        let (big, title) = (conversation(10, 5000), conversation(90_000, 300));
        // The conversation was parked when the title request came.
        let (mut e, s) = d.load();
        s.lock().unwrap().live = b"big".to_vec();
        e.linear_cached = big.clone();
        e.park_live().unwrap();
        s.lock().unwrap().live = b"title".to_vec();
        e.linear_cached = title.clone();
        e.save_sequence(&d.file()).unwrap();
        assert_eq!(d.saved(&e), 5000);
        let (mut e, s) = d.load();
        restore(&mut e, &d, &next_turn(&big));
        assert_eq!(s.lock().unwrap().live, b"big", "the parked state, not the live one");

        // Without parking the title request is all there is: the file stays.
        let (mut e, s) = d.load();
        e.linear_cached = title.clone();
        e.save_sequence(&d.file()).unwrap();
        assert_eq!((s.lock().unwrap().saves, d.saved(&e)), (0, 5000));
        s.lock().unwrap().live = b"another".to_vec();
        e.linear_cached = conversation(90_000, REPLACES_ANY as u32);
        e.save_sequence(&d.file()).unwrap();
        assert_eq!(d.saved(&e), REPLACES_ANY, "long enough to be a conversation of its own");

        // Nor does a damaged file stay.
        let mut b = std::fs::read(d.file()).unwrap();
        let at = b.len() - 13;
        b[at] ^= 1;
        std::fs::write(d.file(), b).unwrap();
        let (mut e, _) = d.load();
        restore(&mut e, &d, &next_turn(&conversation(90_000, REPLACES_ANY as u32)));
        assert!(e.kv_cache_loaded && e.seq_damaged && e.linear_cached.is_empty());
        e.linear_cached = title;
        e.save_sequence(&d.file()).unwrap();
        assert_eq!(d.saved(&e), 300);
    }

    /// The model may be elsewhere than the engine thinks, say after drafts that were not taken back.
    #[test]
    fn seq_file_never_takes_a_state_of_another_position() {
        let d = Dir::new("step");
        let (one, two) = (conversation(10, 5000), conversation(10, 6000));
        let (mut e, s) = d.load();
        s.lock().unwrap().len = Some(5000);
        e.linear_cached = one;
        e.save_sequence(&d.file()).unwrap();
        for has in [5999, 6001] {
            s.lock().unwrap().len = Some(has);
            e.linear_cached = two.clone();
            let why = e.save_sequence(&d.file()).unwrap_err().to_string();
            assert!(why.contains(&format!("holds {has} tokens of a conversation of 6000")), "{why}");
            assert_eq!((s.lock().unwrap().saves, d.saved(&e)), (1, 5000), "the file stays");
        }
        s.lock().unwrap().len = Some(6000);
        e.save_sequence(&d.file()).unwrap();
        assert_eq!(d.saved(&e), 6000);
    }

    /// The model comes back with a smaller context: the file is good, so a short conversation does not take its place.
    #[test]
    fn seq_file_longer_than_the_context_stays() {
        let d = Dir::new("context");
        let (big, title) = (conversation(10, 4992), conversation(90_000, 320));
        let (mut e, _) = d.load();
        e.linear_cached = big.clone();
        e.linear_snap = Some((big[..3000].to_vec(), b"turn start".to_vec()));
        e.save_sequence(&d.file()).unwrap();
        let file = std::fs::read(d.file()).unwrap();
        let (mut e, s) = d.load();
        e.max_ctx = 4991;
        // The prompt fits: it goes on from the start of the last turn.
        restore(&mut e, &d, &next_turn(&big[..3000]));
        assert!(e.kv_cache_loaded && !e.seq_damaged && e.linear_cached.is_empty());
        assert_eq!(s.lock().unwrap().loads, 0);
        e.linear_cached = title.clone();
        e.save_sequence(&d.file()).unwrap();
        assert!(std::fs::read(d.file()).unwrap() == file, "the file has changed");
        let (mut e, s) = d.load();
        e.max_ctx = 4992;
        restore(&mut e, &d, &next_turn(&big[..3000]));
        assert_eq!((s.lock().unwrap().loads, e.linear_cached == big), (1, true));

        // A sliding-window model, whose context is its KV pages.
        std::fs::remove_file(d.file()).unwrap();
        let (mut e, _) = d.load_ring();
        finish_ring(&mut e, &big);
        e.save_kv_cache(&d.file()).unwrap();
        let (mut e, s) = d.load_ring();
        e.pager = RadixPager::new(311);
        e.load_kv_cache(&d.file(), &next_turn(&big)).unwrap();
        assert!(e.kv_cache_loaded && !e.seq_damaged);
        finish_ring(&mut e, &title);
        e.save_kv_cache(&d.file()).unwrap();
        assert_eq!((s.lock().unwrap().loads, d.saved(&e)), (0, 4992));
    }

    #[test]
    fn seq_file_never_takes_a_conversation_with_images() {
        let d = Dir::new("images");
        let (mut e, s) = d.load();
        // Up to the last token of the vocabulary; the keys of an image lie above it.
        let text = conversation(95_500, 4500);
        assert_eq!(text[4499] as usize, e.cfg.n_vocab - 1);
        // The longest one, with the keys a prompt gets for an image.
        let image = crate::vision::VisionEmbeds::new((10, 10), vec![vec![0.5]; 100], Vec::new());
        let spans = [ImageSpan { start: 5000, image: 0 }];
        let pictures = e.image_cache_keys(&conversation(20_000, 6000), &spans, &[Arc::new(image)]);
        assert!(pictures[5000..5100].iter().all(|&k| k as usize > e.cfg.n_vocab));
        e.linear_cached = pictures.clone();
        e.save_sequence(&d.file()).unwrap();
        assert_eq!((s.lock().unwrap().saves, d.file().exists()), (0, false));
        // Live beside a parked one of text, then parked itself.
        for (first, last) in [(&text, &pictures), (&pictures, &text)] {
            let _ = std::fs::remove_file(d.file());
            let (mut e, _) = d.load();
            e.linear_cached = first.clone();
            e.park_live().unwrap();
            e.linear_cached = last.clone();
            e.save_sequence(&d.file()).unwrap();
            assert_eq!(d.saved(&e), 4500);
        }
    }
}

#[cfg(test)]
mod ring_tests {
    use super::*;

    const ID: &str = "muse.gguf|123|muse-glimmer|Q8|52|256|K8V4|swa2048/162";
    /// Bytes of a page in the fake KV.
    const PAGE: usize = 8;

    /// Muse Glimmer's window, one sliding-window layer and one global one.
    fn plan() -> SwaPlan {
        SwaPlan {
            window: 2048,
            chunk: 512,
            ring_pages: 162,
            n_leases: 2,
            layer_swa: vec![true, false],
        }
    }

    /// What the engine and the executor keep between two turns, with one value per page for the KV.
    struct Model {
        plan: SwaPlan,
        leases: SwaLeases,
        pager: RadixPager,
        kv: [Vec<u8>; 2],
    }

    impl Model {
        fn new(pages: usize) -> Self {
            let plan = plan();
            Self {
                leases: SwaLeases::new(plan.n_leases),
                pager: RadixPager::new(pages),
                kv: [vec![0; plan.pool_pages() * PAGE], vec![0; pages * PAGE]],
                plan,
            }
        }

        /// The KV of logical page `p` of `tokens`: depends on everything up to its end, as the real one does.
        fn page_kv(tokens: &[u32], p: usize, layer: usize) -> [u8; PAGE] {
            let end = tokens.len().min((p + 1) * PAGE_TOKENS);
            let h = tokens[..end]
                .iter()
                .fold(layer as u64 + 7, |h, &t| (h ^ t as u64).wrapping_mul(0x0100_0000_01b3));
            h.to_le_bytes()
        }

        /// A finished request: resumes as `swa_begin` does and evaluates the rest, with `drafts` rejected positions at the
        /// end. Returns where it resumed.
        fn turn(&mut self, tokens: &[u32], drafts: usize) -> usize {
            let pm = self.pager.match_prefix(&tokens[..tokens.len() - 1]);
            let mut pages = pm.pages;
            let (lease, k) = match self.leases.adopt(&self.plan, tokens, pages.len()) {
                Some(v) => v,
                None => (self.leases.acquire().unwrap(), 0),
            };
            self.pager.release(&pages[k / PAGE_TOKENS..]);
            pages.truncate(k / PAGE_TOKENS);
            while pages.len() < tokens.len().div_ceil(PAGE_TOKENS) {
                pages.push(self.pager.alloc_page().unwrap());
            }
            for p in k / PAGE_TOKENS..pages.len() {
                self.set(0, self.plan.page(lease, p), Self::page_kv(tokens, p, 0));
                self.set(1, pages[p], Self::page_kv(tokens, p, 1));
            }
            for p in pages.len()..(tokens.len() + drafts).div_ceil(PAGE_TOKENS) {
                self.set(0, self.plan.page(lease, p), [0xee; PAGE]);
            }
            self.pager.insert_prefix(tokens, &pages);
            self.pager.release(&pages);
            self.leases.retain_written(lease, tokens.to_vec(), tokens.len() + drafts);
            k
        }

        fn set(&mut self, layer: usize, page: u32, v: [u8; PAGE]) {
            self.kv[layer][page as usize * PAGE..][..PAGE].copy_from_slice(&v);
        }

        /// Checks every page a request over `tokens` that resumed at `k` reads, then puts everything back.
        fn check_window(&mut self, tokens: &[u32], k: usize) {
            let pm = self.pager.match_prefix(&tokens[..k]);
            assert_eq!(pm.matched_tokens, k);
            let (lease, at, held) = self.leases.adopt_keeping(&self.plan, tokens, k / PAGE_TOKENS).expect("a ring");
            assert_eq!(at, k);
            for p in 0..k / PAGE_TOKENS {
                let got = &self.kv[1][pm.pages[p] as usize * PAGE..][..PAGE];
                assert_eq!(got, Self::page_kv(tokens, p, 1), "global page {p}");
            }
            for p in k.saturating_sub(self.plan.window) / PAGE_TOKENS..k / PAGE_TOKENS {
                let got = &self.kv[0][self.plan.page(lease, p) as usize * PAGE..][..PAGE];
                assert_eq!(got, Self::page_kv(tokens, p, 0), "window page {p}");
            }
            self.pager.release(&pm.pages);
            self.leases.retain(lease, held);
        }

        fn save(&mut self, path: &Path, on_disk: Option<&[u32]>) -> Option<usize> {
            let (kv, plan) = (&self.kv, &self.plan);
            let r = save_ring(
                (path, ID, false),
                (plan, &self.leases),
                &mut self.pager,
                256,
                on_disk,
                |pages, lease, w| {
                    for (layer, kv) in kv.iter().enumerate() {
                        for (first, n) in plan.page_runs(layer, lease, pages) {
                            w.write_all(&kv[first as usize * PAGE..][..n * PAGE]).unwrap();
                        }
                    }
                    Ok(true)
                },
            );
            r.unwrap().map(|(n, _)| n)
        }

        fn restore(&mut self, path: &Path, id: &str, prompt: &[u32]) -> Result<Option<usize>, Refused> {
            let (kv, plan) = (&mut self.kv, &self.plan);
            let r = restore_ring(path, id, (plan, &mut self.leases), &mut self.pager, prompt, |pages, lease, r| {
                for (layer, kv) in kv.iter_mut().enumerate() {
                    for (first, n) in plan.page_runs(layer, lease, pages) {
                        r.read_exact(&mut kv[first as usize * PAGE..][..n * PAGE])
                            .map_err(|e| EngineError::Backend(e.to_string()))?;
                    }
                }
                Ok(true)
            });
            r.map(|t| t.map(|t| t.len()))
        }

        /// Nothing of a refused file may stay behind.
        fn assert_empty(&self) {
            assert_eq!((self.pager.free_pages(), self.pager.cached_pages()), (self.pager.capacity(), 0));
            assert_eq!(self.leases.n_retained(), 0);
        }
    }

    struct Tmp(PathBuf);

    impl Tmp {
        fn new(name: &str) -> Self {
            Self(std::env::temp_dir().join(format!("ocak-ringfile-{name}-{}.bin", std::process::id())))
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn seq(n: u32) -> Vec<u32> {
        (0..n).map(|i| i * 7 % 50_021).collect()
    }

    fn with(head: &[u32], more: u32) -> Vec<u32> {
        [head, &(90_000..90_000 + more).collect::<Vec<_>>()].concat()
    }

    /// Whatever the next prompt is, a reloaded model resumes where one that kept running does, on the same KV.
    #[test]
    fn ring_file_resumes_where_the_live_model_does() {
        let f = Tmp::new("same");
        for (len, drafts) in [(300, 0), (1000, 0), (2600, 5), (9003, 0), (9003, 5), (30_000, 5)] {
            let talk = seq(len);
            let mut hits = 0;
            for keep in [
                0,
                10,
                200,
                len - 2000.min(len),
                len - 700.min(len),
                len - 500.min(len),
                len - 100,
                len - 1,
                len,
            ] {
                let next = with(&talk[..keep as usize], 40);
                let mut live = Model::new(4000);
                live.turn(&seq(280).iter().map(|t| t + 1).collect::<Vec<_>>(), 0); // another one before it
                live.turn(&talk, drafts);
                assert_eq!(live.save(&f.0, None), Some(talk.len() / 16 * 16));
                let mut fresh = Model::new(4000);
                let restored = fresh.restore(&f.0, ID, &next);
                let k = live.turn(&next, 0);
                assert_eq!(restored.is_ok(), k > 0, "{len} tokens, {keep} kept: {restored:?}");
                if k > 0 {
                    hits += 1;
                    fresh.check_window(&next, k);
                } else {
                    assert!(matches!(restored, Err(Refused::NotNow)));
                    fresh.assert_empty();
                }
                assert_eq!(fresh.turn(&next, 0), k, "{len} tokens, {keep} kept");
            }
            assert!(hits >= 3, "{len} tokens: {hits}");
        }
    }

    #[test]
    fn ring_file_damage_and_other_models_are_ignored() {
        let f = Tmp::new("damage");
        let mut m = Model::new(1000);
        assert!(matches!(m.restore(&f.0, ID, &seq(4000)), Ok(None)), "no file");
        let talk = seq(5000);
        m.turn(&talk, 0);
        m.save(&f.0, None).unwrap();
        let next = with(&talk, 10);
        let refused = |id: &str, pages: usize| {
            let mut m = Model::new(pages);
            let why = m.restore(&f.0, id, &next).unwrap_err();
            m.assert_empty();
            match why {
                Refused::Unusable(why) | Refused::Load(LoadError::Damaged(why)) => why,
                why => panic!("{why:?}"),
            }
        };
        assert_eq!(refused("other", 1000), "it belongs to another model or KV layout");
        assert_eq!(refused(ID, 300), "it is longer than the context");
        let whole = std::fs::read(&f.0).unwrap();
        for at in [whole.len() - 13, whole.len() - 2000] {
            let mut bad = whole.clone();
            bad[at] ^= 1;
            std::fs::write(&f.0, &bad).unwrap();
            assert_eq!(refused(ID, 1000), "its checksum is wrong");
        }
        std::fs::write(&f.0, &whole[..whole.len() - 100]).unwrap();
        assert_eq!(refused(ID, 1000), "it is cut off");
        seq_file::write(&f.0, ID, Kind::Linear, &talk, None, |_| Ok(true)).unwrap();
        assert_eq!(refused(ID, 1000), "it holds another kind of conversation");
    }

    #[test]
    fn ring_file_takes_the_longest_conversation() {
        let f = Tmp::new("longest");
        let mut m = Model::new(1000);
        assert_eq!(m.save(&f.0, None), None, "no conversation");
        let talk = seq(5000);
        m.turn(&talk, 0);
        m.turn(&with(&[], 400), 0);
        assert_eq!(m.save(&f.0, None), Some(4992), "not the short request after it");
        std::fs::remove_file(&f.0).unwrap();
        assert_eq!(m.save(&f.0, Some(&talk[..4992])), None, "on disk already");
        assert!(!f.0.exists());
        m.save(&f.0, None).unwrap();
        // Its pages are gone (as after `clear_kv`): there is nothing to resume, and the file stays.
        m.pager.clear();
        assert_eq!(m.save(&f.0, None), None);

        let len = || SeqFile::open(&f.0, ID).unwrap().unwrap().tokens.len();
        let mut m = Model::new(1000);
        m.turn(&with(&[], 400), 0);
        assert_eq!((m.save(&f.0, None), len()), (None, 4992), "a short one does not replace it");
        m.turn(&with(&[], 4096), 0);
        assert_eq!((m.save(&f.0, None), len()), (Some(4096), 4096));
        assert_eq!(m.pager.free_pages() + m.pager.cached_pages(), m.pager.capacity());
    }

    #[test]
    fn ring_file_waits_for_its_conversation() {
        let f = Tmp::new("waits");
        let mut m = Model::new(1000);
        let talk = seq(5000);
        m.turn(&talk, 5);
        m.save(&f.0, None).unwrap();
        let next = with(&talk, 40);
        // A title request first: it leaves the file for the conversation, which then resumes as if nothing had come.
        let mut m = Model::new(1000);
        let title = with(&[], 300);
        assert!(matches!(m.restore(&f.0, ID, &title), Err(Refused::NotNow)));
        m.assert_empty();
        m.turn(&title, 0);
        assert_eq!(m.restore(&f.0, ID, &next).unwrap(), Some(4992));
        m.check_window(&next, 4992);
        // What is in memory gets as far.
        assert!(matches!(m.restore(&f.0, ID, &next), Err(Refused::NotNow)));
        assert_eq!(m.turn(&next, 0), 4992);

        // Both rings are in use: the file is still there for a later prompt.
        let mut m = Model::new(1000);
        let used = [m.leases.acquire().unwrap(), m.leases.acquire().unwrap()];
        assert!(matches!(m.restore(&f.0, ID, &next), Err(Refused::Busy(_))));
        m.leases.release(used[0]);
        assert_eq!(m.restore(&f.0, ID, &next).unwrap(), Some(4992));
    }
}
