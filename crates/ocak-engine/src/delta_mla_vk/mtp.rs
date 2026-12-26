//! Drafting with GigaChat 4's multi-token-prediction head: one more MLA layer with a dense FFN that takes the embedding of
//! a token and the model's output for the token before it, and predicts the token after. It continues from its own output,
//! so one pass over it per draft. Its logits come from the model's own output table: the head's copy is the same table.
//!
//! The executor keeps the outputs of the last rows on the GPU (`Trail`), so whatever ran before, a prompt, single steps
//! or a verify, the head catches up on it with the next draft. It has a KV cache of its own, which may start anywhere: its
//! attention depends on the distance between tokens only.

use super::*;
use crate::exec::NO_TOKEN;

/// Outputs of the model kept for the head, and with them how far back it looks when it starts anew.
pub(super) const KEPT_ROWS: usize = 256;
/// Tokens in the head's KV cache; when it is full the head starts anew.
const CACHE_TOKENS: usize = 4096;
/// Where in `MtpHead::ids` the probabilities start.
const PROBS: usize = SLOT_ROWS;
/// Drafts are kept while the head gives all of them together at least this probability (`OCAK_MTP_MIN_PROB`).
const MIN_PROB: f32 = 0.8;
/// Rows of one catch-up pass.
const FEED_ROWS: usize = 64;

/// What the head has seen of the working sequence. A pair `i` is the model's output at position `i` with token `i + 1`.
#[derive(Default)]
pub(super) struct Trail {
    /// Positions whose outputs are kept, without gaps: `lo..hi`.
    lo: usize,
    hi: usize,
    /// Their tokens, at `position % KEPT_ROWS`.
    tokens: Vec<u32>,
    /// Pairs in the head's cache: `base..fed`, from slot 0 on.
    base: usize,
    fed: usize,
}

/// Pairs to feed, `first..=last`, from cache slot `slot` on; the last one gives the first draft.
#[derive(Debug, PartialEq)]
struct Feed {
    first: usize,
    last: usize,
    slot: usize,
}

impl Trail {
    pub fn clear(&mut self) {
        (self.lo, self.hi, self.base, self.fed) = (0, 0, 0, 0);
    }

    /// The model ran `tokens` from `pos` on and their outputs are kept (at most `KEPT_ROWS`).
    pub fn record(&mut self, pos: usize, tokens: &[u32]) {
        self.tokens.resize(KEPT_ROWS, 0);
        if pos < self.lo || pos > self.hi {
            // Not a continuation.
            (self.lo, self.base, self.fed) = (pos, 0, 0);
        } else if pos < self.hi {
            // Rejected drafts, or a shorter prefix of the same text: the pair before `pos` gets another token.
            self.fed = self.fed.min(pos.saturating_sub(1));
        }
        for (i, &t) in tokens.iter().enumerate() {
            self.tokens[(pos + i) % KEPT_ROWS] = t;
        }
        self.hi = pos + tokens.len();
        self.lo = self.lo.max(self.hi.saturating_sub(KEPT_ROWS));
    }

    /// What to feed before drafting `drafts` tokens after the one at `pos`; None without the output before it.
    fn feed(&mut self, pos: usize, drafts: usize) -> Option<Feed> {
        if pos <= self.lo || pos > self.hi {
            return None;
        }
        let last = pos - 1;
        // Later outputs belong to rejected drafts.
        self.hi = pos;
        self.fed = self.fed.min(last);
        if self.fed <= self.base || self.fed < self.lo || last - self.base + drafts > CACHE_TOKENS {
            (self.base, self.fed) = (self.lo, self.lo);
        }
        let f = Feed {
            first: self.fed,
            last,
            slot: self.fed - self.base,
        };
        self.fed = pos;
        Some(f)
    }
}

/// Whether to run the head more than once per step: only while the later drafts are often likely enough to be kept.
struct Chain {
    /// How often a second draft was kept, recent ones counting more.
    kept: f32,
    /// Steps with one pass since the last longer chain.
    single: u32,
}

impl Default for Chain {
    fn default() -> Self {
        Self { kept: 0.5, single: 0 }
    }
}

impl Chain {
    /// A pass takes about a third of what a right draft saves (GigaChat 4 on an RX 6700 XT).
    const WORTH: f32 = 0.35;
    /// Steps after which a longer chain is tried again.
    const RETRY: u32 = 8;

    fn passes(&self, most: usize) -> usize {
        if self.kept >= Self::WORTH || self.single >= Self::RETRY {
            most
        } else {
            most.min(1)
        }
    }

    /// Of `passes` drafts, `kept` were likely enough.
    fn done(&mut self, passes: usize, kept: usize) {
        if passes >= 2 {
            self.single = 0;
            self.kept += 0.1 * (f32::from(u8::from(kept >= 2)) - self.kept);
        } else {
            self.single += 1;
        }
    }
}

pub(super) struct MtpHead {
    enorm: VkNorm,
    pub hnorm: VkNorm,
    eh_proj: WeightBuf,
    norms: [VkNorm; 2],
    post: [VkNorm; 2],
    mla: Box<VkMla>,
    ffn: [WeightBuf; 3],
    /// None: the model's output norm.
    norm: Option<VkNorm>,
    /// The head's KV cache.
    seq: SeqSet,
    /// Kept outputs of the model, past `hnorm`, at `position % KEPT_ROWS`.
    hidden: Buffer,
    /// Rows of a normed embedding and a normed output.
    pairs: Buffer,
    /// The token to continue, the drafts, and from `PROBS` on their probabilities.
    ids: Buffer,
    /// Recurrent states after each verified token but the last.
    pub snaps: Vec<SeqSet>,
    pub trail: Trail,
    min_prob: f32,
    chain: Chain,
    /// Rows of the last verify.
    verified: usize,
}

impl MtpHead {
    /// The head of `g`, None without one, with `OCAK_DISABLE_MTP`, or when it does not fit.
    pub fn load(ctx: &Arc<VkContext>, g: &GgufFile, c: &DeltaMlaCfg, work: &SeqSet) -> Option<Self> {
        let il = c.n_layer();
        let has = g.tensor(&format!("blk.{il}.nextn.eh_proj.weight")).is_some();
        if !has || c.streams.is_some() || !c.gated_norms || std::env::var_os("OCAK_DISABLE_MTP").is_some() {
            return None;
        }
        match Self::try_load(ctx, g, c, work) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!(
                    "ocak: {}: no speculative decoding, its draft head could not be loaded ({e})",
                    c.arch
                );
                None
            }
        }
    }

    fn try_load(ctx: &Arc<VkContext>, g: &GgufFile, c: &DeltaMlaCfg, work: &SeqSet) -> Result<Self, EngineError> {
        let (il, ne) = (c.n_layer(), c.n_embd);
        let mut hc = c.clone();
        hc.delta.push(false);
        hc.n_dense = il + 1;
        let l = hc.layer(g, il)?;
        let (Mixer::Mla(mla), Ffn::Dense(ffn), [Some(p0), Some(p1)]) = (&l.mixer, &l.ffn, &l.post) else {
            return Err(EngineError::Unsupported("unexpected layer".into()));
        };
        let drafts = std::env::var("OCAK_MTP_DRAFTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, SLOT_ROWS - 1);
        let states: u64 = work.states().map(Buffer::size).sum();
        let weights: u64 = g
            .tensors
            .iter()
            .filter(|t| {
                t.name.starts_with(&format!("blk.{il}.")) && !t.name.contains("embed_tokens") && !t.name.contains("shared_head_head")
            })
            .map(|t| t.n_bytes)
            .sum();
        if !crate::qwen4_vk::vram_fits(ctx, states * drafts as u64 + weights) {
            return Err(EngineError::Unsupported("VRAM full".into()));
        }
        let mk = |bytes: usize| ctx.create_device_buffer(bytes as u64).map_err(be);
        let norm = |s: &str| VkNorm::load(ctx, &c.norm(g, &format!("blk.{il}.nextn.{s}"), ne)?);
        let like = |v: &[Buffer]| -> Result<Vec<Buffer>, EngineError> { v.iter().map(|b| mk(b.size() as usize)).collect() };
        let own_norm = g.tensor(&format!("blk.{il}.nextn.shared_head_norm.weight")).is_some();
        Ok(Self {
            enorm: norm("enorm")?,
            hnorm: norm("hnorm")?,
            eh_proj: upload_weight(ctx, g, &c.mat(g, &format!("blk.{il}.nextn.eh_proj.weight"), 2 * ne, ne)?, false)?,
            norms: [VkNorm::load(ctx, &l.norms[0])?, VkNorm::load(ctx, &l.norms[1])?],
            post: [VkNorm::load(ctx, p0)?, VkNorm::load(ctx, p1)?],
            mla: Box::new(VkMla::load(ctx, g, mla, false)?),
            ffn: load_glu(ctx, g, ffn)?,
            norm: own_norm.then(|| norm("shared_head_norm")).transpose()?,
            seq: SeqSet {
                kv: vec![mk(CACHE_TOKENS / PAGE_TOKENS * kv_page(c) as usize)?],
                cap: CACHE_TOKENS,
                ..SeqSet::default()
            },
            hidden: mk(KEPT_ROWS * ne * 4)?,
            pairs: mk(FEED_ROWS * 2 * ne * 4)?,
            ids: mk(64)?,
            snaps: (0..drafts)
                .map(|_| {
                    Ok(SeqSet {
                        conv: like(&work.conv)?,
                        state: like(&work.state)?,
                        ..SeqSet::default()
                    })
                })
                .collect::<Result<_, EngineError>>()?,
            trail: Trail::default(),
            min_prob: std::env::var("OCAK_MTP_MIN_PROB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(MIN_PROB),
            chain: Chain::default(),
            verified: 0,
        })
    }

    /// Most drafts per step.
    pub fn drafts(&self) -> usize {
        self.snaps.len()
    }

    /// Verifies of at most `rows` rows; returns the drafts that leaves.
    pub fn limit_rows(&mut self, rows: usize) -> usize {
        self.snaps.truncate(rows.saturating_sub(1));
        self.drafts()
    }

    /// Keeps `n` rows of `h`, the outputs from position `pos` on.
    pub fn store_hidden(&self, rec: &mut Recorder<'_>, h: &Buffer, pos: usize, n: usize) {
        let rb = self.hidden.size() / KEPT_ROWS as u64;
        let at = pos % KEPT_ROWS;
        let first = n.min(KEPT_ROWS - at);
        rec.copy_buf_region(h, 0, &self.hidden, at as u64 * rb, first as u64 * rb);
        rec.copy_buf_region(h, first as u64 * rb, &self.hidden, 0, (n - first) as u64 * rb);
    }
}

impl DeltaMlaVkExec {
    /// Drafts are kept down to this probability (all of a step together).
    #[doc(hidden)]
    pub fn set_min_draft_prob(&mut self, p: f32) {
        if let Some(m) = &mut self.mtp {
            m.min_prob = p;
        }
    }

    /// Up to `n` drafts after `token` at `pos`.
    pub(super) fn draft(&mut self, token: u32, pos: usize, n: usize) -> Result<Vec<u32>, EngineError> {
        let Some(m) = self.mtp.as_mut().filter(|_| n > 0) else {
            return Ok(Vec::new());
        };
        let (n, min_prob) = (m.chain.passes(n.min(m.drafts())), m.min_prob);
        let Some(feed) = m.trail.feed(pos, n) else {
            return Ok(Vec::new());
        };
        let r = self.run_head(token, &feed, n);
        if let Some(m) = self.mtp.as_mut().filter(|_| r.is_err()) {
            m.trail.clear();
        }
        let mut all = 1.0;
        let likely = r?.into_iter().take_while(|d| {
            all *= d.1;
            all >= min_prob
        });
        let drafts: Vec<u32> = likely.map(|d| d.0).collect();
        if let Some(m) = &mut self.mtp {
            m.chain.done(n, drafts.len());
        }
        Ok(drafts)
    }

    /// The drafts with their probabilities.
    fn run_head(&self, token: u32, feed: &Feed, n: usize) -> Result<Vec<(u32, f32)>, EngineError> {
        let Some(m) = &self.mtp else {
            return Ok(Vec::new());
        };
        let (c, b) = (&self.cfg, &self.b);
        let (ne, n_vocab) = (c.n_embd as u32, c.n_vocab as u32);
        let half = ne as u64 * 4;
        let mut rec = self.begin()?;
        // The embeddings are in `b.x`: they become the first halves of the pairs, the rows of `h` from `row0` on the second
        // ones; the projected and normed rows are then in `b.cur`.
        let enter = |rec: &mut Recorder<'_>, h: &Buffer, row0: usize, bt: u32| {
            if let Some((up, down)) = &m.enorm.gate {
                rec.gated_norm(&b.x, [&m.enorm.w, up, down], &m.pairs, (ne, ne, 2 * ne), 0, false, c.eps, 1.0, bt);
            }
            rec.barrier();
            for t in 0..bt {
                let row = (row0 + t as usize) % KEPT_ROWS;
                rec.copy_buf_region(h, row as u64 * half, &m.pairs, (2 * t as u64 + 1) * half, half);
            }
            Self::proj(rec, &m.eh_proj, &m.pairs, &b.x, bt);
            rec.barrier();
            self.norm(rec, &m.norms[0], &b.x, &b.cur, 0, bt, false);
            rec.barrier();
        };
        // Pairs without a prediction only leave their keys and values.
        let rows = FEED_ROWS.min(self.pb);
        let mut at = feed.first;
        while at < feed.last {
            let bt = rows.min(feed.last - at);
            let tokens: Vec<u32> = (at + 1..=at + bt).map(|p| m.trail.tokens[p % KEPT_ROWS]).collect();
            rec.embed_batch(self.embd.ty, &self.embd.buf, &tokens, &b.x, 0, ne);
            rec.barrier();
            enter(&mut rec, &m.hidden, at, bt as u32);
            Self::proj(&mut rec, &m.mla.kv_a, &b.cur, &b.kv_raw, bt as u32);
            rec.barrier();
            let width = c.latent + c.n_rot;
            self.latent_norm(&mut rec, &m.mla.kv_norm, &b.kv_raw, (c.latent, width), c.latent_scale.1, bt as u32);
            rec.barrier();
            let slot = feed.slot + at - feed.first;
            self.rope(&mut rec, &b.q_full, &b.kv_raw, &m.seq.kv[0], slot as u32, bt as u32);
            rec.barrier();
            at += bt;
        }
        rec.update(&m.ids, 0, bytemuck::bytes_of(&token));
        let slot0 = feed.slot + feed.last - feed.first;
        for i in 0..n {
            rec.embed_id(self.embd.ty, &self.embd.buf, &m.ids, i as u32, &b.x, 0, ne);
            rec.barrier();
            let (h, row) = if i == 0 { (&m.hidden, feed.last) } else { (&b.upd, 0) };
            enter(&mut rec, h, row, 1);
            self.record_mla(&mut rec, &m.mla, 0, &[], &m.seq, (slot0 + i) as u32, 1);
            rec.barrier();
            self.norm(&mut rec, &m.post[0], &b.upd, &b.x, 0, 1, true);
            rec.barrier();
            self.norm(&mut rec, &m.norms[1], &b.x, &b.cur, 0, 1, false);
            rec.barrier();
            self.record_dense(&mut rec, &m.ffn, 1);
            rec.barrier();
            self.norm(&mut rec, &m.post[1], &b.upd, &b.x, 0, 1, true);
            rec.barrier();
            self.norm(&mut rec, m.norm.as_ref().unwrap_or(&self.output_norm), &b.x, &b.cur, 0, 1, false);
            rec.barrier();
            Self::proj(&mut rec, self.output.as_ref().unwrap_or(&self.embd), &b.cur, &b.logits, 1);
            self.norm(&mut rec, &m.hnorm, &b.cur, &b.upd, 0, 1, false);
            rec.barrier();
            rec.argmax_at(&b.logits, 0, &m.ids, i as u32 + 1, n_vocab);
            rec.barrier();
            rec.token_prob(&b.logits, &m.ids, i as u32 + 1, (PROBS + i) as u32, n_vocab, c.logit_cap);
        }
        let mut ids = [0u32; 2 * SLOT_ROWS];
        rec.finish_and_read(&mut [(&m.ids, 0, bytemuck::cast_slice_mut(&mut ids))])
            .map_err(be)?;
        let drafts = ids[1..=n].iter().zip(&ids[PROBS..]).map(|(&t, &p)| (t, f32::from_bits(p)));
        Ok(drafts.take_while(|d| d.0 != NO_TOKEN && d.0 < n_vocab).collect())
    }

    /// Runs a known token and drafts after it; None when they cannot be rolled back.
    pub(super) fn verify(&mut self, tokens: &[u32], pos0: usize, want: Want) -> Result<Option<Results>, EngineError> {
        match &mut self.mtp {
            Some(m) if tokens.len() <= m.drafts() + 1 => m.verified = tokens.len(),
            _ => return Ok(None),
        }
        self.run_chunk(tokens, pos0, want).map(Some)
    }

    /// The recurrent states as they were after token `k` of the last verify. Later rows of the KV cache are overwritten.
    pub(super) fn restore(&mut self, k: usize) -> Result<(), EngineError> {
        let Some(m) = self.mtp.as_ref().filter(|m| k + 1 < m.verified) else {
            return Ok(());
        };
        let mut rec = self.begin()?;
        for (from, to) in m.snaps[k].states().zip(self.seq.work.states()) {
            rec.copy_buf_region(from, 0, to, 0, to.size());
        }
        rec.finish_and_wait().map_err(be)
    }
}

#[cfg(test)]
mod tests {
    use super::{Chain, Feed, Trail, CACHE_TOKENS, KEPT_ROWS};

    fn feed(t: &mut Trail, pos: usize) -> Option<(usize, usize, usize)> {
        t.feed(pos, 2).map(|Feed { first, last, slot }| (first, last, slot))
    }

    #[test]
    fn the_head_catches_up() {
        let mut t = Trail::default();
        assert_eq!(feed(&mut t, 0), None);
        // A prompt of 10 tokens: the pairs of all but its last output wait for the next token.
        t.record(0, &[7; 10]);
        assert_eq!(feed(&mut t, 10), Some((0, 9, 0)));
        // Two drafts were verified with the token, one was right.
        t.record(10, &[1, 2, 3]);
        assert_eq!(feed(&mut t, 12), Some((10, 11, 10)));
        // Three plain steps.
        for p in 12..15 {
            t.record(p, &[p as u32]);
        }
        assert_eq!(feed(&mut t, 15), Some((12, 14, 12)));
        assert_eq!(t.tokens[12], 12);
        // The same text up to position 5 goes on differently.
        t.record(5, &[9; 3]);
        assert_eq!(feed(&mut t, 8), Some((4, 7, 4)));
        // A gap: the outputs in between are not there.
        t.record(20, &[9; 3]);
        assert_eq!(feed(&mut t, 20), None);
        assert_eq!(feed(&mut t, 23), Some((20, 22, 0)));
    }

    #[test]
    fn long_chains_only_while_they_pay() {
        let mut c = Chain::default();
        let mut passes = |kept: usize, steps: usize| {
            let mut sum = 0;
            for _ in 0..steps {
                let n = c.passes(2);
                c.done(n, kept.min(n));
                sum += n;
            }
            sum
        };
        assert!(passes(1, 100) < 120);
        // Back to two within a few retries.
        assert!(passes(2, 100) > 170);
        assert_eq!(passes(2, 10), 20);
    }

    #[test]
    fn the_head_starts_anew() {
        let mut t = Trail::default();
        t.record(1000, &[1; KEPT_ROWS]);
        let end = 1000 + KEPT_ROWS;
        assert_eq!(feed(&mut t, end), Some((1000, end - 1, 0)));
        // More plain steps than outputs are kept.
        for p in end..end + KEPT_ROWS + 5 {
            t.record(p, &[1]);
        }
        let end = end + KEPT_ROWS + 5;
        assert_eq!(feed(&mut t, end), Some((end - KEPT_ROWS, end - 1, 0)));
        // Its cache runs full.
        let mut most = 0;
        for p in end..end + 2 * CACHE_TOKENS {
            t.record(p, &[1]);
            let (first, last, slot) = feed(&mut t, p + 1).unwrap();
            most = most.max(slot + last - first + 2);
        }
        assert_eq!(most, CACHE_TOKENS);
    }
}
