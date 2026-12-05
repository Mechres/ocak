//! Fixed-page (16-token) KV cache allocator with Copy-on-Write Radix prefix tree.
use rustc_hash::FxHashMap;
use serde::Serialize;
use std::collections::BTreeSet;

pub const PAGE_TOKENS: usize = 16;
pub type PageId = u32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Always a multiple of `PAGE_TOKENS`.
    pub matched_tokens: usize,
    /// Physical pages (already incref'd for the caller).
    pub pages: Vec<PageId>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct PagerStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub allocs: u64,
}

#[derive(Debug, Clone)]
struct PageMeta {
    refcount: u32,
    node_id: Option<usize>,
    last_access: u64,
}

#[derive(Debug, Clone)]
struct Node {
    parent: Option<usize>,
    key: [u32; PAGE_TOKENS],
    page: PageId,
    children: FxHashMap<[u32; PAGE_TOKENS], usize>,
    alive: bool,
    /// If present in `evict_lru`, holds the exact `last_access` key stored there.
    in_lru: Option<u64>,
}

#[derive(Debug)]
pub struct RadixPager {
    pages: Vec<PageMeta>,
    free_list: Vec<PageId>,
    nodes: Vec<Node>,
    free_nodes: Vec<usize>,
    roots: FxHashMap<[u32; PAGE_TOKENS], usize>,
    /// Ordered index of evictable leaves (`alive && children.is_empty() && refcount == 0`).
    evict_lru: BTreeSet<(u64, usize)>,
    clock: u64,
    stats: PagerStats,
}

impl RadixPager {
    pub fn new(n_pages: usize) -> Self {
        let pages = (0..n_pages)
            .map(|_| PageMeta {
                refcount: 0,
                node_id: None,
                last_access: 0,
            })
            .collect();
        let free_list = (0..n_pages as PageId).rev().collect();
        Self {
            pages,
            free_list,
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            roots: FxHashMap::default(),
            evict_lru: BTreeSet::new(),
            clock: 0,
            stats: PagerStats::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.pages.len()
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn sync_evictable(&mut self, nid: usize) {
        if let Some(old_t) = self.nodes[nid].in_lru.take() {
            self.evict_lru.remove(&(old_t, nid));
        }
        let n = &self.nodes[nid];
        if n.alive && n.children.is_empty() {
            let pm = &self.pages[n.page as usize];
            if pm.refcount == 0 {
                let t = pm.last_access;
                self.evict_lru.insert((t, nid));
                self.nodes[nid].in_lru = Some(t);
            }
        }
    }

    pub fn match_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        let mut matched = Vec::new();
        let mut cur: Option<usize> = None;
        for chunk in tokens.chunks_exact(PAGE_TOKENS) {
            let key: [u32; PAGE_TOKENS] = chunk.try_into().unwrap();
            let next = match cur {
                None => self.roots.get(&key).copied(),
                Some(nid) => self.nodes[nid].children.get(&key).copied(),
            };
            match next {
                Some(nid) => {
                    let pid = self.nodes[nid].page;
                    let t = self.tick();
                    let pm = &mut self.pages[pid as usize];
                    pm.refcount += 1;
                    pm.last_access = t;
                    self.sync_evictable(nid);
                    matched.push(pid);
                    cur = Some(nid);
                }
                None => {
                    self.stats.misses += 1;
                    break;
                }
            }
        }
        self.stats.hits += matched.len() as u64;
        PrefixMatch {
            matched_tokens: matched.len() * PAGE_TOKENS,
            pages: matched,
        }
    }

    pub fn alloc_page(&mut self) -> Option<PageId> {
        if let Some(pid) = self.free_list.pop() {
            let t = self.tick();
            let pm = &mut self.pages[pid as usize];
            debug_assert_eq!(pm.refcount, 0);
            debug_assert!(pm.node_id.is_none());
            pm.refcount = 1;
            pm.last_access = t;
            self.stats.allocs += 1;
            return Some(pid);
        }
        // Evict LRU zero-refcount leaf node in O(log N).
        let (_, nid) = self.evict_lru.pop_first()?;
        self.nodes[nid].in_lru = None;
        let pid = self.nodes[nid].page;
        self.unlink_leaf(nid);
        let t = self.tick();
        let pm = &mut self.pages[pid as usize];
        pm.node_id = None;
        pm.refcount = 1;
        pm.last_access = t;
        self.stats.evictions += 1;
        self.stats.allocs += 1;
        Some(pid)
    }

    fn unlink_leaf(&mut self, nid: usize) {
        if let Some(old_t) = self.nodes[nid].in_lru.take() {
            self.evict_lru.remove(&(old_t, nid));
        }
        let (parent, key) = {
            let n = &mut self.nodes[nid];
            debug_assert!(n.children.is_empty());
            n.alive = false;
            n.children.clear();
            (n.parent, n.key)
        };
        match parent {
            None => {
                self.roots.remove(&key);
            }
            Some(p) => {
                self.nodes[p].children.remove(&key);
                self.sync_evictable(p);
            }
        }
        self.free_nodes.push(nid);
    }

    pub fn insert_prefix(&mut self, tokens: &[u32], pages: &[PageId]) {
        let full = (tokens.len() / PAGE_TOKENS).min(pages.len());
        let mut cur: Option<usize> = None;
        for i in 0..full {
            let key: [u32; PAGE_TOKENS] = tokens[i * PAGE_TOKENS..(i + 1) * PAGE_TOKENS].try_into().unwrap();
            let existing = match cur {
                None => self.roots.get(&key).copied(),
                Some(nid) => self.nodes[nid].children.get(&key).copied(),
            };
            if let Some(nid) = existing {
                let t = self.tick();
                let pid = self.nodes[nid].page;
                self.pages[pid as usize].last_access = t;
                self.sync_evictable(nid);
                cur = Some(nid);
                continue;
            }
            let pid = pages[i];
            if self.pages[pid as usize].refcount == 0 {
                // A freed page may already be reallocated: never bind it into the tree.
                break;
            }
            if self.pages[pid as usize].node_id.is_some() {
                // Already bound elsewhere in the tree; stop extending.
                break;
            }
            let node = Node {
                parent: cur,
                key,
                page: pid,
                children: FxHashMap::default(),
                alive: true,
                in_lru: None,
            };
            let new_nid = if let Some(slot) = self.free_nodes.pop() {
                self.nodes[slot] = node;
                slot
            } else {
                let idx = self.nodes.len();
                self.nodes.push(node);
                idx
            };
            match cur {
                None => {
                    self.roots.insert(key, new_nid);
                }
                Some(p) => {
                    self.nodes[p].children.insert(key, new_nid);
                    self.sync_evictable(p);
                }
            }
            let t = self.tick();
            let pm = &mut self.pages[pid as usize];
            pm.node_id = Some(new_nid);
            pm.last_access = t;
            self.sync_evictable(new_nid);
            cur = Some(new_nid);
        }
    }

    pub fn release(&mut self, pages: &[PageId]) {
        for &pid in pages {
            let (become_zero, nid_opt) = {
                let pm = &mut self.pages[pid as usize];
                if pm.refcount > 0 {
                    pm.refcount -= 1;
                    if pm.refcount == 0 {
                        if pm.node_id.is_none() {
                            self.free_list.push(pid);
                            (false, None)
                        } else {
                            (true, pm.node_id)
                        }
                    } else {
                        (false, None)
                    }
                } else {
                    (false, None)
                }
            };
            if become_zero {
                if let Some(nid) = nid_opt {
                    self.sync_evictable(nid);
                }
            }
        }
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    pub fn cached_pages(&self) -> usize {
        self.nodes.iter().filter(|n| n.alive).count()
    }

    pub fn node_slots(&self) -> usize {
        self.nodes.len()
    }

    pub fn stats(&self) -> PagerStats {
        self.stats
    }

    pub fn export_cached(&self) -> Vec<(Vec<u32>, PageId)> {
        let mut out = Vec::new();
        let mut path = Vec::new();
        for &nid in self.roots.values() {
            self.dfs_export(nid, &mut path, &mut out);
        }
        out
    }

    fn dfs_export(&self, nid: usize, path: &mut Vec<u32>, out: &mut Vec<(Vec<u32>, PageId)>) {
        let n = &self.nodes[nid];
        if !n.alive {
            return;
        }
        path.extend_from_slice(&n.key);
        out.push((path.clone(), n.page));
        for &child in n.children.values() {
            self.dfs_export(child, path, out);
        }
        path.truncate(path.len() - PAGE_TOKENS);
    }

    pub fn clear(&mut self) {
        let n = self.pages.len();
        *self = Self::new(n);
    }
}

/// Host-RAM Q8_0 compressed KV page store (the disk prefix cache's in-memory form).
/// Compresses each 32-float block into `[f32 scale (4B) + 32 x i8 (32B)]` = 36B (3.55x reduction).
///
/// Entries are keyed by their full token prefix (exact matching: a page can only be restored for
/// the very tokens it was computed from). Restores walk a prefix chain from depth 1 and stop at the
/// first missing depth, so eviction keeps chains intact: least recently stored first, never a
/// prefix of the entry being added, and an evicted entry takes its (now unreachable) descendants
/// with it.
#[derive(Default)]
pub struct CompressedKvStore {
    pages: FxHashMap<Vec<u32>, StoredPage>,
    max_bytes: usize,
    /// Payload plus key bytes.
    used_bytes: usize,
    tick: u64,
}

struct StoredPage {
    comp: Vec<u8>,
    /// Store order (higher = more recent).
    tick: u64,
}

fn entry_bytes(key: &[u32], comp: &[u8]) -> usize {
    comp.len() + key.len() * 4
}

impl CompressedKvStore {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            pages: FxHashMap::default(),
            max_bytes,
            used_bytes: 0,
            tick: 0,
        }
    }

    pub fn compress_f32(src: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity((src.len() / 32) * 36);
        for blk in src.chunks_exact(32) {
            let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&d.to_le_bytes());
            for &v in blk {
                out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    }

    pub fn decompress_f32(src: &[u8], dst: &mut [f32]) {
        for (blk, out) in src.chunks_exact(36).zip(dst.chunks_exact_mut(32)) {
            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            for i in 0..32 {
                out[i] = (blk[4 + i] as i8) as f32 * d;
            }
        }
    }

    pub fn put(&mut self, prefix_key: Vec<u32>, kv_f32: &[f32]) -> bool {
        if !kv_f32.len().is_multiple_of(32) {
            return false; // the block format would silently drop the tail
        }
        let comp = Self::compress_f32(kv_f32);
        self.insert_compressed(prefix_key, comp)
    }

    /// Decompresses the entry for `prefix_key` into `dst`. Returns false when the entry is missing
    /// or was stored with a different size than `dst` (a page of another model / KV layout).
    pub fn get(&self, prefix_key: &[u32], dst: &mut [f32]) -> bool {
        if let Some(e) = self.pages.get(prefix_key) {
            if !dst.len().is_multiple_of(32) || e.comp.len() != dst.len() / 32 * 36 {
                return false;
            }
            Self::decompress_f32(&e.comp, dst);
            true
        } else {
            false
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }
    pub fn len(&self) -> usize {
        self.pages.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Stores an already compressed page as the most recent entry, evicting older entries (see
    /// the type docs) to stay within the budget. Returns false when it does not fit.
    pub fn insert_compressed(&mut self, key: Vec<u32>, comp: Vec<u8>) -> bool {
        let need = entry_bytes(&key, &comp);
        if need > self.max_bytes {
            return false;
        }
        if let Some(old) = self.pages.remove(&key) {
            self.used_bytes -= entry_bytes(&key, &old.comp);
        }
        while self.used_bytes.saturating_add(need) > self.max_bytes {
            if !self.evict_one(&key) {
                return false;
            }
        }
        self.tick += 1;
        self.used_bytes += need;
        self.pages.insert(key, StoredPage { comp, tick: self.tick });
        true
    }

    /// Evicts the least recently stored entry that is not a prefix of `keep` (which is about to
    /// be added; its ancestors must stay restorable), together with its descendants.
    fn evict_one(&mut self, keep: &[u32]) -> bool {
        let victim = self
            .pages
            .iter()
            .filter(|(k, _)| !keep.starts_with(k))
            .min_by_key(|(k, e)| (e.tick, std::cmp::Reverse(k.len())))
            .map(|(k, _)| k.clone());
        let Some(victim) = victim else { return false };
        let doomed: Vec<Vec<u32>> = self.pages.keys().filter(|k| k.starts_with(&victim)).cloned().collect();
        for k in doomed {
            if let Some(e) = self.pages.remove(&k) {
                self.used_bytes -= entry_bytes(&k, &e.comp);
            }
        }
        true
    }

    /// Entries from least to most recently stored.
    fn ordered(&self) -> Vec<(&Vec<u32>, &StoredPage)> {
        let mut v: Vec<_> = self.pages.iter().collect();
        v.sort_by_key(|(_, e)| e.tick);
        v
    }
}

/// Disk-backed compressed KV prefix cache. Each entry is keyed by the token prefix whose KV it
/// holds; entries survive process restarts and can be restored instead of re-prefilling.
///
/// Binary file: magic `OCAKKV02`, u32 id length + id bytes, then per entry (least recently stored
/// first) u32 key length, key u32s, u32 payload length, payload; all little endian. A file with
/// another magic (e.g. the old JSON format) or id is ignored and replaced on the next flush.
pub struct KvFileCache {
    path: std::path::PathBuf,
    id: String,
    store: CompressedKvStore,
    dirty: bool,
}

const KV_FILE_MAGIC: &[u8; 8] = b"OCAKKV02";

/// Parses a cache file into `store` (entries in file order = least recent first).
fn read_kv_file(bytes: &[u8], id: &str, store: &mut CompressedKvStore) -> Option<()> {
    struct Rd<'a>(&'a [u8]);
    impl<'a> Rd<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            if n > self.0.len() {
                return None;
            }
            let (a, b) = self.0.split_at(n);
            self.0 = b;
            Some(a)
        }
        fn u32(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
    }
    let mut r = Rd(bytes);
    if r.take(8)? != KV_FILE_MAGIC {
        return None;
    }
    let id_len = r.u32()? as usize;
    if r.take(id_len)? != id.as_bytes() {
        return None;
    }
    while !r.0.is_empty() {
        let klen = r.u32()? as usize;
        let key: Vec<u32> = r
            .take(klen.checked_mul(4)?)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let clen = r.u32()? as usize;
        let comp = r.take(clen)?.to_vec();
        store.insert_compressed(key, comp);
    }
    Some(())
}

impl KvFileCache {
    /// Opens the cache file at `path` for the model/KV layout named by `id`. Entries written under a
    /// different `id` are discarded, so one file can never feed KV of one model into another.
    pub fn open(path: impl Into<std::path::PathBuf>, max_bytes: usize, id: &str) -> Self {
        let path = path.into();
        let mut store = CompressedKvStore::new(max_bytes);
        if let Ok(bytes) = std::fs::read(&path) {
            if read_kv_file(&bytes, id, &mut store).is_none() {
                store = CompressedKvStore::new(max_bytes);
            }
        }
        Self {
            path,
            id: id.to_string(),
            store,
            dirty: false,
        }
    }

    pub fn put(&mut self, prefix: &[u32], kv_f32: &[f32]) -> bool {
        if self.store.put(prefix.to_vec(), kv_f32) {
            self.dirty = true;
            true
        } else {
            false
        }
    }

    pub fn get(&self, prefix: &[u32], dst: &mut [f32]) -> bool {
        self.store.get(prefix, dst)
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }
    pub fn used_bytes(&self) -> usize {
        self.store.used_bytes()
    }

    /// Writes the cache atomically (temp file + rename) when it has changed since the last flush.
    pub fn flush(&mut self) -> std::io::Result<()> {
        use std::io::Write;
        if !self.dirty {
            return Ok(());
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = self.path.with_extension(format!(
            "tmp{}.{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos())
        ));
        let write = || -> std::io::Result<()> {
            let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
            w.write_all(KV_FILE_MAGIC)?;
            w.write_all(&(self.id.len() as u32).to_le_bytes())?;
            w.write_all(self.id.as_bytes())?;
            for (key, e) in self.store.ordered() {
                w.write_all(&(key.len() as u32).to_le_bytes())?;
                for t in key {
                    w.write_all(&t.to_le_bytes())?;
                }
                w.write_all(&(e.comp.len() as u32).to_le_bytes())?;
                w.write_all(&e.comp)?;
            }
            // On disk before the rename, so a crash leaves the old file or the complete new one.
            w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
            std::fs::rename(&tmp, &self.path)
        };
        if let Err(e) = write() {
            // A failed write (disk full) must not leave a temp file of up to the cache budget behind.
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        self.dirty = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(base: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| base + i).collect()
    }

    #[test]
    fn prefix_sharing_and_lru_eviction() {
        let mut p = RadixPager::new(4);
        let t1 = seq(100, 32); // 2 full pages
        let p0 = p.alloc_page().unwrap();
        let p1 = p.alloc_page().unwrap();
        p.insert_prefix(&t1, &[p0, p1]);
        p.release(&[p0, p1]);
        assert_eq!(p.cached_pages(), 2);
        assert_eq!(p.free_pages(), 2);

        // Second sequence shares first 16 tokens, diverges on second 16
        let mut t2 = t1[..16].to_vec();
        t2.extend(seq(500, 16));
        let m = p.match_prefix(&t2);
        assert_eq!(m.matched_tokens, 16);
        assert_eq!(m.pages, vec![p0]);
        let p2 = p.alloc_page().unwrap();
        p.insert_prefix(&t2, &[p0, p2]);
        p.release(&[p0, p2]);
        assert_eq!(p.cached_pages(), 3);

        // Allocate remaining free page + trigger LRU eviction of leaf p1
        let p3 = p.alloc_page().unwrap();
        let p4 = p.alloc_page().unwrap();
        assert_eq!(p4, p1);
        assert_eq!(p.stats().evictions, 1);
        p.release(&[p3, p4]);
    }

    #[test]
    fn exhaustion_returns_none_when_all_pinned() {
        let mut p = RadixPager::new(2);
        let a = p.alloc_page().unwrap();
        let b = p.alloc_page().unwrap();
        assert!(p.alloc_page().is_none());
        p.release(&[a]);
        assert_eq!(p.alloc_page(), Some(a));
        p.release(&[a, b]);
        assert_eq!(p.free_pages(), 2);
    }

    #[test]
    fn export_cached_paths() {
        let mut p = RadixPager::new(4);
        let t = seq(1, 32);
        let a = p.alloc_page().unwrap();
        let b = p.alloc_page().unwrap();
        p.insert_prefix(&t, &[a, b]);
        let ex = p.export_cached();
        assert_eq!(ex.len(), 2);
        assert!(ex.iter().any(|(path, pid)| path == &t[..16] && *pid == a));
        assert!(ex.iter().any(|(path, pid)| path == &t[..32] && *pid == b));
        p.release(&[a, b]);
    }

    #[test]
    fn disk_cache_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ocak-kv-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.json");
        let kv: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.07).sin() * 3.0).collect();
        {
            let mut cache = KvFileCache::open(&path, 1 << 20, "m");
            assert!(cache.put(&[7, 8, 9], &kv));
            cache.flush().unwrap();
        }
        let cache = KvFileCache::open(&path, 1 << 20, "m");
        let mut out = vec![0f32; kv.len()];
        assert!(cache.get(&[7, 8, 9], &mut out));
        let err = kv.iter().zip(&out).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        assert!(err < 0.02, "roundtrip error {err}");
        // A page of a different size (other model / KV layout) is rejected, not half-copied.
        let mut wrong = vec![0f32; kv.len() * 2];
        assert!(!cache.get(&[7, 8, 9], &mut wrong));
        // A file written for another model identity is ignored.
        let other = KvFileCache::open(&path, 1 << 20, "other-model");
        assert!(other.is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn compressed_store_eviction_keeps_restore_chains_intact() {
        let page = vec![0.5f32; 64];
        let one = (64 / 32) * 36;
        let chain = |base: u32, depth: usize| -> Vec<u32> { (0..depth as u32 * 16).map(|i| base + i).collect() };
        // Budget for exactly three pages (payload + 16..48 key words).
        let mut st = CompressedKvStore::new(3 * one + (16 + 32 + 48) * 4);
        assert!(st.put(chain(1000, 1), &page));
        assert!(st.put(chain(1000, 2), &page));
        assert!(st.put(chain(5000, 1), &page));
        // New chain needs room: the oldest chain (1000) is evicted whole, never 5000's depth 1.
        assert!(st.put(chain(5000, 2), &page));
        assert!(st.put(chain(5000, 3), &page));
        let mut buf = vec![0f32; 64];
        assert!(!st.get(&chain(1000, 1), &mut buf) && !st.get(&chain(1000, 2), &mut buf));
        for d in 1..=3 {
            assert!(st.get(&chain(5000, d), &mut buf), "depth {d} of the current chain");
        }
        // A chain deeper than the budget does not evict its own ancestors.
        assert!(!st.put(chain(5000, 4), &page));
        for d in 1..=3 {
            assert!(st.get(&chain(5000, d), &mut buf));
        }
    }

    #[test]
    fn disk_cache_binary_roundtrip_keeps_store_order() {
        let dir = std::env::temp_dir().join(format!("ocak-kv-bin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.bin");
        let page = vec![0.25f32; 64];
        let one = (64 / 32) * 36 + 16 * 4;
        {
            let mut c = KvFileCache::open(&path, 2 * one, "m");
            assert!(c.put(&seq(1, 16), &page));
            assert!(c.put(&seq(100, 16), &page));
            c.flush().unwrap();
        }
        let mut c = KvFileCache::open(&path, 2 * one, "m");
        assert_eq!(c.len(), 2);
        // The reopened store keeps the order: adding one more evicts the oldest (seq 1).
        assert!(c.put(&seq(200, 16), &page));
        let mut buf = vec![0f32; 64];
        assert!(!c.get(&seq(1, 16), &mut buf));
        assert!(c.get(&seq(100, 16), &mut buf) && c.get(&seq(200, 16), &mut buf));
        // A truncated file is ignored rather than half-loaded.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
        assert!(KvFileCache::open(&path, 2 * one, "m").is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn compressed_kv_q8_roundtrip_and_budget() {
        let kv: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.13).sin() * 2.5).collect();
        let mut store = CompressedKvStore::new(4096);
        assert!(store.put(vec![1, 2, 3], &kv));
        assert_eq!(store.used_bytes(), (1024 / 32) * 36 + 3 * 4);
        let mut out = vec![0f32; 1024];
        assert!(store.get(&[1, 2, 3], &mut out));
        let max_err = kv.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 0.025, "max_err={max_err}");
    }

    #[test]
    fn radix_tree_reclaims_dead_nodes_bounded() {
        let mut p = RadixPager::new(8);
        for round in 0u32..500 {
            let toks = seq(round * 100 + 1, 32);
            let a = p.alloc_page().unwrap();
            let b = p.alloc_page().unwrap();
            p.insert_prefix(&toks, &[a, b]);
            p.release(&[a, b]);
        }
        assert!(p.node_slots() <= 8, "node_slots leaked: {}", p.node_slots());
        assert!(p.stats().evictions > 900);
    }
}
