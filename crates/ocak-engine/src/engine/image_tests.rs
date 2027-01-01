//! Qwen4 chats with pictures, and prompts whose client leaves, on the single-request path, without a GPU: a stand-in
//! executor whose next token depends on every token, picture row and RoPE triple it was fed, so a wrong resume point or
//! position changes the reply.

use super::*;
use crate::vision::VisionEmbeds;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;

const LETTERS: u32 = 16;
const START: &str = "<|im_start|>";
const PAD: &str = "<|image_pad|>";
/// Tokens per prefill batch of the stand-in.
const BATCH: usize = 64;

/// One sequence: a cache by position, and a recurrent state that cannot go back.
#[derive(Clone, Default)]
struct Seq {
    cache: Vec<(u64, [i32; 3])>,
    state: u64,
}

fn hash(v: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

impl Seq {
    fn push(&mut self, what: u64, pos: usize, rope: [i32; 3]) {
        assert!(pos <= self.cache.len(), "position gap at {pos}");
        self.cache.truncate(pos);
        self.cache.push((what, rope));
        self.state = hash((self.state, what, rope));
    }
    fn next(&self) -> u32 {
        (hash((self.state, &self.cache)) % LETTERS as u64) as u32
    }
}

#[derive(Default)]
struct Shared {
    seq: Seq,
    parked: Vec<Option<Seq>>,
    /// Positions evaluated for the last request.
    evaluated: usize,
    rejected: usize,
    /// Position and length of the text batches of the last request.
    batches: Vec<(usize, usize)>,
}

struct StandIn {
    sh: Arc<Mutex<Shared>>,
    delta: i64,
    logits: Vec<f32>,
    draft: Seq,
    drafts: usize,
    undo: Vec<Seq>,
    keep_at: Option<usize>,
    kept: Option<(usize, Vec<u8>)>,
}

impl StandIn {
    fn step(&mut self, what: u64, pos: usize, rope: [i32; 3]) -> u32 {
        let mut sh = self.sh.lock().unwrap();
        sh.evaluated += 1;
        sh.seq.push(what, pos, rope);
        let t = sh.seq.next();
        self.logits.fill(0.0);
        self.logits[t as usize] = 1.0;
        t
    }
    fn rope(&self, pos: usize) -> [i32; 3] {
        [(pos as i64 + self.delta) as i32; 3]
    }
}

impl Executor for StandIn {
    fn name(&self) -> String {
        "stand-in".into()
    }
    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.sh.lock().unwrap().seq = Seq::default();
        Ok(())
    }
    fn forward(&mut self, token: u32, pos: usize, _: &[u32], _: Out) -> Result<(), EngineError> {
        let rope = self.rope(pos);
        self.step(token as u64, pos, rope);
        Ok(())
    }
    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, pt: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_batch_until(tokens, pos0, pt, out, None, &mut || false).map(|_| ())
    }
    // The batches of `Qwen4VkExec::forward_batch_until`.
    fn forward_batch_until(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        pt: &[u32],
        out: Out,
        _: Option<usize>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(usize, Vec<Vec<f32>>), EngineError> {
        let rows = (0..tokens.len()).map(|i| vec![(pos0 + i) as f32]).collect();
        for (i, batch) in tokens.chunks(BATCH).enumerate() {
            if i > 0 && stop() {
                return Ok((i * BATCH, rows));
            }
            let pos = pos0 + i * BATCH;
            if self.keep_at.is_some_and(|k| (pos..pos + batch.len()).contains(&k)) {
                self.keep_at = None;
                self.kept = self.export_linear_state()?.map(|b| (pos, b));
            }
            self.sh.lock().unwrap().batches.push((pos, batch.len()));
            for (j, &t) in batch.iter().enumerate() {
                self.forward(t, pos + j, pt, out)?;
            }
        }
        Ok((tokens.len(), rows))
    }
    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        pt: &[u32],
        _: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let out = Out {
            logits: true,
            hidden: true,
        };
        self.forward_batch_until(tokens, pos0, pt, out, None, &mut || false)
            .map(|(_, rows)| rows)
    }
    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.delta = delta;
        Ok(())
    }
    fn forward_image_embd(&mut self, embd: &[f32], _: &[&[f32]], pos: usize, rope: [i32; 3], _: &[u32], _: Out) -> Result<(), EngineError> {
        self.step(hash(embd.iter().map(|x| x.to_bits()).collect::<Vec<_>>()), pos, rope);
        Ok(())
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn hidden(&self) -> &[f32] {
        &[1.0]
    }
    fn supports_hybrid_slots(&self) -> bool {
        true
    }
    // As on Qwen4: the state blob holds no caches, those below it have to be right already.
    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let sh = self.sh.lock().unwrap();
        Ok(Some(
            [sh.seq.cache.len() as u64, sh.seq.state]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ))
    }
    fn import_linear_state(&mut self, b: &[u8]) -> Result<bool, EngineError> {
        let v = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let mut sh = self.sh.lock().unwrap();
        assert!(sh.seq.cache.len() >= v(0) as usize);
        sh.seq.cache.truncate(v(0) as usize);
        sh.seq.state = v(8);
        Ok(true)
    }
    fn keep_linear_state(&mut self, at: Option<usize>) -> Option<(usize, Vec<u8>)> {
        self.keep_at = at;
        self.kept.take()
    }
    fn park_sequence(&mut self, id: usize, _: usize) -> Result<bool, EngineError> {
        let mut sh = self.sh.lock().unwrap();
        let s = sh.seq.clone();
        if sh.parked.len() <= id {
            sh.parked.resize(id + 1, None);
        }
        sh.parked[id] = Some(s);
        Ok(true)
    }
    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        let mut sh = self.sh.lock().unwrap();
        sh.seq = sh.parked[id].take().unwrap();
        Ok(true)
    }
    fn mtp_hidden(&self) -> &[f32] {
        &[1.0]
    }
    fn mtp_warm(&mut self, hs: &[Vec<f32>], tokens: &[u32], _: usize) -> Result<usize, EngineError> {
        let sh = self.sh.lock().unwrap();
        for (h, &t) in hs.iter().zip(tokens).filter(|_| hs.len() > 1) {
            // The row of a position goes with the token after it.
            assert_eq!(sh.seq.cache[h[0] as usize + 1].0, t as u64);
        }
        Ok(hs.len())
    }
    /// Right most of the time, so that verifies end both ways.
    fn mtp_draft(&mut self, h: Option<&[f32]>, token: u32, _: usize) -> Result<u32, EngineError> {
        if h.is_some() {
            self.draft = self.sh.lock().unwrap().seq.clone();
        }
        let pos = self.draft.cache.len();
        let rope = self.rope(pos);
        self.draft.push(token as u64, pos, rope);
        self.drafts += 1;
        Ok((self.draft.next() + u32::from(self.drafts.is_multiple_of(5))) % LETTERS)
    }
    fn forward_verify_argmax(&mut self, tokens: &[u32], pos0: usize, _: &[u32]) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        self.undo.clear();
        let mut v = Vec::new();
        for (i, &t) in tokens.iter().enumerate() {
            let rope = self.rope(pos0 + i);
            v.push(self.step(t as u64, pos0 + i, rope));
            self.undo.push(self.sh.lock().unwrap().seq.clone());
        }
        Ok(Some((v, vec![vec![1.0]; tokens.len()])))
    }
    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let mut sh = self.sh.lock().unwrap();
        sh.rejected += 1;
        sh.seq = self.undo[k].clone();
        Ok(())
    }
}

/// A one-layer model file: only its tokenizer and sizes are used.
fn tiny_model(path: &Path) {
    const E: u64 = 32;
    let mut tokens: Vec<String> = (0..LETTERS).map(|i| ((b'a' + i as u8) as char).to_string()).collect();
    tokens.extend([START, "<|im_end|>", "<|vision_start|>", PAD, "<|vision_end|>"].map(String::from));
    let v = tokens.len() as u64;
    let s = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    for (k, val) in [
        ("general.architecture", "llama"),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "default"),
    ] {
        s(&mut kv, k);
        kv.extend(8u32.to_le_bytes());
        s(&mut kv, val);
        n_kv += 1;
    }
    for (k, val) in [
        ("llama.block_count", 1u32),
        ("llama.embedding_length", E as u32),
        ("llama.attention.head_count", 2),
        ("llama.attention.head_count_kv", 2),
        ("llama.feed_forward_length", 32),
        ("llama.context_length", 4096),
        ("tokenizer.ggml.eos_token_id", LETTERS + 1),
    ] {
        s(&mut kv, k);
        kv.extend(4u32.to_le_bytes());
        kv.extend(val.to_le_bytes());
        n_kv += 1;
    }
    s(&mut kv, "llama.attention.layer_norm_rms_epsilon");
    kv.extend(6u32.to_le_bytes());
    kv.extend(1e-6f32.to_le_bytes());
    s(&mut kv, "tokenizer.ggml.tokens");
    kv.extend(9u32.to_le_bytes());
    kv.extend(8u32.to_le_bytes());
    kv.extend(v.to_le_bytes());
    tokens.iter().for_each(|t| s(&mut kv, t));
    s(&mut kv, "tokenizer.ggml.token_type");
    kv.extend(9u32.to_le_bytes());
    kv.extend(5u32.to_le_bytes());
    kv.extend(v.to_le_bytes());
    (0..v as u32).for_each(|i| kv.extend((if i < LETTERS { 1i32 } else { 3 }).to_le_bytes()));
    n_kv += 3;
    let tensors: [(&str, &[u64]); 12] = [
        ("token_embd.weight", &[E, v]),
        ("output_norm.weight", &[E]),
        ("output.weight", &[E, v]),
        ("blk.0.attn_norm.weight", &[E]),
        ("blk.0.attn_q.weight", &[E, E]),
        ("blk.0.attn_k.weight", &[E, E]),
        ("blk.0.attn_v.weight", &[E, E]),
        ("blk.0.attn_output.weight", &[E, E]),
        ("blk.0.ffn_norm.weight", &[E]),
        ("blk.0.ffn_gate.weight", &[E, E]),
        ("blk.0.ffn_up.weight", &[E, E]),
        ("blk.0.ffn_down.weight", &[E, E]),
    ];
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(n_kv.to_le_bytes());
    b.extend(kv);
    let mut off = 0u64;
    for (name, dims) in tensors {
        s(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(off.to_le_bytes());
        off += (dims.iter().product::<u64>() * 4).next_multiple_of(32);
    }
    b.resize(b.len().next_multiple_of(32) + off as usize, 0);
    std::fs::write(path, b).unwrap();
}

/// A Qwen4 engine around the stand-in, with or without the MTP path.
fn engine(tag: &str, mtp: bool) -> (NativeEngine, Arc<Mutex<Shared>>) {
    let path = std::env::temp_dir().join(format!("ocak-image-reuse-{tag}-{}.gguf", std::process::id()));
    tiny_model(&path);
    let opts = EngineOptions {
        backend: BackendKind::CpuAvx2,
        max_ctx: 4096,
        kv_pages: 300,
    };
    let mut e = NativeEngine::load(&path, opts).unwrap();
    let _ = std::fs::remove_file(&path);
    let sh = Arc::new(Mutex::new(Shared::default()));
    e.exec = Box::new(StandIn {
        sh: Arc::clone(&sh),
        delta: 0,
        logits: vec![0.0; e.cfg.n_vocab],
        draft: Seq::default(),
        drafts: 0,
        undo: Vec::new(),
        keep_at: None,
        kept: None,
    });
    e.cfg.arch = "qwen4exp".into();
    e.cfg.is_hybrid = true;
    e.cfg.rope_sections = Some([1, 1, 1, 0]);
    e.rec_ok = false;
    e.linear_export = true;
    e.native_mtp = mtp;
    e.verify_cap = if mtp { 3 } else { 0 };
    e.prompt_lookup = false;
    (e, sh)
}

fn picture(rows: usize, cols: usize, seed: f32) -> Arc<VisionEmbeds> {
    let main = (0..rows * cols).map(|i| vec![seed + i as f32; 32]).collect();
    Arc::new(VisionEmbeds::new((rows, cols), main, Vec::new()))
}

struct Reply {
    text: String,
    cache_n: usize,
    /// Tokens and positions the executor ended with.
    seq: Seq,
    evaluated: usize,
    needs_solo: bool,
}

fn request(prompt: &str, images: &[Arc<VisionEmbeds>]) -> GenRequest {
    GenRequest {
        prompt: prompt.to_string().into(),
        parse_special: true,
        max_tokens: 24,
        sampler: SamplerParams {
            temperature: 0.0,
            ..Default::default()
        },
        stop: Vec::new(),
        json_mode: false,
        json_schema: None,
        forced_call: None,
        logprobs: None,
        thinking: None,
        images: images.to_vec(),
        hiddens: None,
        call_tokens: None,
    }
}

fn ask(e: &mut NativeEngine, sh: &Mutex<Shared>, prompt: &str, images: &[Arc<VisionEmbeds>]) -> Reply {
    sh.lock().unwrap().evaluated = 0;
    sh.lock().unwrap().batches.clear();
    let req = request(prompt, images);
    let r = e.generate(&req, |_, _| true).unwrap();
    let sh = sh.lock().unwrap();
    Reply {
        text: r.text,
        cache_n: r.timings.cache_n,
        seq: sh.seq.clone(),
        evaluated: sh.evaluated,
        needs_solo: e.needs_solo(&req),
    }
}

/// The reply of an engine that has seen nothing before.
fn full(e: &mut NativeEngine, sh: &Mutex<Shared>, prompt: &str, images: &[Arc<VisionEmbeds>]) -> Reply {
    e.clear_kv();
    let r = ask(e, sh, prompt, images);
    assert_eq!(r.cache_n, 0);
    r
}

fn same(a: &Reply, b: &Reply) {
    assert_eq!(a.text, b.text);
    // The last token of a reply is evaluated only when it was a draft.
    let n = a.seq.cache.len().min(b.seq.cache.len());
    assert!(a.seq.cache.len().max(b.seq.cache.len()) <= n + 1);
    assert_eq!(
        a.seq.cache[..n],
        b.seq.cache[..n],
        "tokens, picture rows or positions differ from a full read"
    );
}

/// Prompts end with a two-token generation header, `<|im_start|>` aside.
fn first_turn() -> String {
    let filler = "abcdefghijklmnop".repeat(20);
    format!("{START}{filler}<|vision_start|>{PAD}<|vision_end|>abc<|im_end|>{START}op")
}

fn next_turn(before: &str, reply: &str, question: &str) -> String {
    format!("{before}{reply}<|im_end|>{START}{question}<|im_end|>{START}op")
}

#[test]
fn image_chat_resumes_like_a_full_read() {
    for mtp in [false, true] {
        let (mut e, sh) = engine(&format!("resume-{mtp}"), mtp);
        let (mut f, fsh) = engine(&format!("full-{mtp}"), mtp);
        let img = [picture(3, 5, 1.0)];
        let p1 = first_turn();
        let r1 = ask(&mut e, &sh, &p1, &img);
        assert_eq!((r1.cache_n, r1.text.len()), (0, 24));
        assert!(r1.needs_solo, "an image request does not go to a slot on Qwen4");
        // The text after the 15 rows of a 3 x 5 picture goes on 5 positions after its start, not 15.
        let at = r1.seq.cache.len() - 1;
        assert_eq!(r1.seq.cache[at].1, [at as i32 - 10; 3]);

        // The whole reply is kept: goes on from its end, or before a last token that was not evaluated.
        let p2 = next_turn(&p1, &r1.text, "bca");
        let r2 = ask(&mut e, &sh, &p2, &img);
        assert!(r2.cache_n >= r1.seq.cache.len() - 1 && r2.cache_n > 340, "cache {}", r2.cache_n);
        same(&r2, &full(&mut f, &fsh, &p2, &img));

        // The reply comes back without its start (reasoning removed): goes on from the start of that turn.
        let p3 = next_turn(&p2, &r2.text[10..], "cab");
        let r3 = ask(&mut e, &sh, &p3, &img);
        let turn2 = e.tokenizer.encode(&p2, true, true).len() - 3 + 14; // before the last marker, picture expanded
        assert_eq!(r3.cache_n, turn2);
        same(&r3, &full(&mut f, &fsh, &p3, &img));

        // The same request again: from the snapshot, which stays for a third time.
        for _ in 0..2 {
            let r = ask(&mut e, &sh, &p3, &img);
            assert!(r.cache_n > turn2 && r.evaluated < 80);
            same(&r, &r3);
        }
        assert_eq!(sh.lock().unwrap().rejected > 0, mtp, "drafts were refused on the way");
    }
}

/// Text batches of `run`, a text run read in one go.
fn batches(run: std::ops::Range<usize>) -> Vec<(usize, usize)> {
    let end = run.end;
    run.step_by(BATCH).map(|at| (at, BATCH.min(end - at))).collect()
}

/// Rounding depends on the batches, so a full read has to keep those it had before image chats could resume.
#[test]
fn a_full_read_keeps_its_batches() {
    for mtp in [false, true] {
        let (mut e, sh) = engine(&format!("batches-{mtp}"), mtp);
        let (mut f, fsh) = engine(&format!("batches-full-{mtp}"), mtp);
        let read = |sh: &Mutex<Shared>, n: usize| -> Vec<(usize, usize)> {
            let sh = sh.lock().unwrap();
            sh.batches.iter().copied().filter(|b| b.0 < n).collect()
        };

        // Without a picture: in two runs, up to the last turn and from there on.
        let text = format!("{START}{}<|im_end|>{START}op", "abcdefghijklmnop".repeat(20));
        ask(&mut e, &sh, &text, &[]);
        assert_eq!(read(&sh, 325), [batches(0..322), batches(322..325)].concat());

        // With one: each text run in one go, whether the text after the picture is short or takes several batches.
        let img = [picture(3, 5, 1.0)];
        let long = first_turn().replace("abc<|im_end|>", &format!("{}<|im_end|>", "ponm".repeat(50)));
        for (p, kept) in [(first_turn(), 337), (long, 337 + 3 * BATCH)] {
            let n = e.tokenizer.encode(&p, true, true).len() + 14; // picture expanded
            let r1 = full(&mut e, &sh, &p, &img);
            assert_eq!(read(&sh, n), [batches(0..322), batches(337..n)].concat());

            // The reply comes back without its start: goes on from the last batch that began before the turn.
            let p2 = next_turn(&p, &r1.text[10..], "bca");
            let r2 = ask(&mut e, &sh, &p2, &img);
            assert_eq!(r2.cache_n, kept);
            same(&r2, &full(&mut f, &fsh, &p2, &img));
        }
    }
}

#[test]
fn another_image_in_the_same_place_is_read() {
    let (mut e, sh) = engine("other", true);
    let (mut f, fsh) = engine("other-full", true);
    let p1 = first_turn();
    let img = picture(3, 4, 1.0);
    // Other content; the same rows in another grid; one row changed.
    let mut one = img.main.clone();
    one[11][31] += 0.5;
    let grid = Arc::new(VisionEmbeds::new((2, 6), img.main.clone(), Vec::new()));
    for other in [picture(3, 4, 2.0), grid, Arc::new(VisionEmbeds::new((3, 4), one, Vec::new()))] {
        e.clear_kv();
        let r1 = ask(&mut e, &sh, &p1, &[Arc::clone(&img)]);
        let p2 = next_turn(&p1, &r1.text, "bca");
        let imgs = [other];
        let r2 = ask(&mut e, &sh, &p2, &imgs);
        assert_eq!(r2.cache_n, 0);
        same(&r2, &full(&mut f, &fsh, &p2, &imgs));
        let r3 = full(&mut f, &fsh, &p2, &[Arc::clone(&img)]);
        assert_ne!(r2.seq.cache, r3.seq.cache);
        assert_ne!(r2.text, r3.text);
    }
}

/// `<|vision_start|>..<|vision_end|>` between two words.
fn with_picture() -> String {
    format!("ab<|vision_start|>{PAD}<|vision_end|>c")
}

#[test]
fn a_new_image_resumes_before_it() {
    for mtp in [false, true] {
        let (mut e, sh) = engine(&format!("new-{mtp}"), mtp);
        let (mut f, fsh) = engine(&format!("new-full-{mtp}"), mtp);
        // 15, 12, 16 and 7 rows that take 5, 6, 4 and 7 positions.
        let imgs = [picture(3, 5, 1.0), picture(6, 2, 50.0), picture(4, 4, 90.0), picture(1, 7, 130.0)];
        let len = |r: &Reply| r.seq.cache.len();

        // Text, then a picture: only the new turn is read.
        let p1 = format!("{START}{}<|im_end|>{START}op", "abcdefghijklmnop".repeat(20));
        let r1 = ask(&mut e, &sh, &p1, &[]);
        let p2 = next_turn(&p1, &r1.text, &with_picture());
        let r2 = ask(&mut e, &sh, &p2, &imgs[..1]);
        assert!(
            r2.cache_n >= len(&r1) - 1 && r2.cache_n > 340 && r2.evaluated < 100,
            "cache {}",
            r2.cache_n
        );
        same(&r2, &full(&mut f, &fsh, &p2, &imgs[..1]));

        // A known picture, text, then a new picture, from the end of the live sequence.
        let p3 = next_turn(&p2, &r2.text, "cab");
        let r3 = ask(&mut e, &sh, &p3, &imgs[..1]);
        let p4 = next_turn(&p3, &r3.text, &with_picture());
        let r4 = ask(&mut e, &sh, &p4, &imgs[..2]);
        assert!(r4.cache_n >= len(&r3) - 1 && r4.evaluated < 100, "cache {}", r4.cache_n);
        same(&r4, &full(&mut f, &fsh, &p4, &imgs[..2]));
        let at = len(&r4) - 1;
        assert_eq!(r4.seq.cache[at].1, [at as i32 - 10 - 6; 3]);

        // The same with the last reply cut: from the snapshot at the start of its turn, which is after two pictures.
        let p5 = next_turn(&p4, &r4.text[10..], &with_picture());
        let r5 = ask(&mut e, &sh, &p5, &imgs[..3]);
        assert_eq!(r5.cache_n, e.tokenizer.encode(&p4, true, true).len() - 3 + 14 + 11);
        same(&r5, &full(&mut f, &fsh, &p5, &imgs[..3]));

        // From host memory, after another chat.
        let side = format!("{START}{}<|im_end|>{START}op", "ponm".repeat(80));
        assert_eq!(ask(&mut e, &sh, &side, &[]).cache_n, 0);
        let p6 = next_turn(&p5, &r5.text, &with_picture());
        let r6 = ask(&mut e, &sh, &p6, &imgs);
        assert!(r6.cache_n >= len(&r5) - 1, "cache {}", r6.cache_n);
        same(&r6, &full(&mut f, &fsh, &p6, &imgs));
        assert_eq!(sh.lock().unwrap().rejected > 0, mtp, "drafts were refused on the way");
    }
}

#[test]
fn never_resumes_inside_an_image() {
    for mtp in [false, true] {
        let (mut e, sh) = engine(&format!("inside-{mtp}"), mtp);
        let (mut f, fsh) = engine(&format!("inside-full-{mtp}"), mtp);
        let img = [picture(3, 5, 1.0)];
        let p = first_turn();
        let whole = full(&mut f, &fsh, &p, &img);
        let mut tokens = e.tokenizer.encode(&p, true, true);
        let spans = e.expand_image_tokens(&mut tokens, &img).unwrap();
        let keys = e.image_cache_keys(&tokens, &spans, &img);
        let start = keys.iter().position(|&k| k as usize > e.cfg.n_vocab).unwrap();
        // No request leaves a sequence that ends among the rows of a picture: make one. Its first and last ends are fine.
        for n in [start, start + 1, start + 7, start + 14, start + 15] {
            e.clear_kv();
            let mut seq = Seq::default();
            for (i, c) in whole.seq.cache[..n].iter().enumerate() {
                seq.push(c.0, i, c.1);
            }
            sh.lock().unwrap().seq = seq;
            e.linear_cached = keys[..n].to_vec();
            let r = ask(&mut e, &sh, &p, &img);
            assert_eq!(
                r.cache_n,
                if n == start || n == start + 15 { n } else { 0 },
                "sequence of {n} tokens"
            );
            same(&r, &whole);
        }
    }
}

#[test]
fn a_parked_image_chat_comes_back() {
    let (mut e, sh) = engine("parked", true);
    let (mut f, fsh) = engine("parked-full", true);
    let img = [picture(3, 5, 1.0)];
    let p1 = first_turn();
    let r1 = ask(&mut e, &sh, &p1, &img);
    // A text request in between has plain positions, and the chat is in host memory meanwhile.
    let side = format!("{START}{}<|im_end|>{START}", "ponm".repeat(80));
    let s = ask(&mut e, &sh, &side, &[]);
    assert_eq!(s.cache_n, 0);
    assert!(s.seq.cache.iter().enumerate().all(|(i, c)| c.1 == [i as i32; 3]));
    same(&s, &full(&mut f, &fsh, &side, &[]));
    let p2 = next_turn(&p1, &r1.text, "bca");
    let r2 = ask(&mut e, &sh, &p2, &img);
    assert!(r2.cache_n > 340, "cache {}", r2.cache_n);
    same(&r2, &full(&mut f, &fsh, &p2, &img));
    // Dropped caches (idle release, unload): read again.
    e.clear_kv();
    let r = ask(&mut e, &sh, &p2, &img);
    assert_eq!(r.cache_n, 0);
    same(&r, &r2);
}

#[test]
fn a_text_prompt_never_resumes_an_image_chat() {
    let (mut e, sh) = engine("text", false);
    let p1 = first_turn();
    let img = [picture(1, 1, 1.0)];
    let r1 = ask(&mut e, &sh, &p1, &img);
    // The same token ids, the picture's marker included, but no picture.
    let ids = e.tokenizer.encode(&next_turn(&p1, &r1.text, "bca"), true, true);
    assert!(ids.starts_with(&e.tokenizer.encode(&p1, true, true)));
    assert_eq!(e.match_prefix_for_prompt(&ids).unwrap().0, 0);
}

/// Asks as the server does, for a client that leaves while batch number `batches` of the prompt is read.
fn leave(e: &mut NativeEngine, sh: &Mutex<Shared>, prompt: &str, batches: usize) -> GenResult {
    sh.lock().unwrap().batches.clear();
    let here = |_: u32, _: &str, _: &[TokenLogprob]| sh.lock().unwrap().batches.len() < batches;
    let r = e.generate_yielding(&request(prompt, &[]), here, &|| false).unwrap();
    e.finished(r)
}

#[test]
fn a_prompt_whose_client_left_goes_on_where_it_stopped() {
    for mtp in [false, true] {
        let (mut e, sh) = engine(&format!("left-{mtp}"), mtp);
        let (mut f, fsh) = engine(&format!("left-full-{mtp}"), mtp);
        let long = |s: &str| format!("{START}{}<|im_end|>{START}op", s.repeat(150));

        // Twice in the same prompt: each time it goes on from there.
        let p1 = long("abcd");
        for (batches, cache_n, read) in [(3, 0, 3 * BATCH), (2, 3 * BATCH, 5 * BATCH)] {
            let r = leave(&mut e, &sh, &p1, batches);
            assert_eq!((r.finish_reason, r.tokens.len()), (FinishReason::Cancelled, 0));
            assert_eq!((r.timings.cache_n, r.timings.prompt_n), (cache_n, read));
            assert_eq!(sh.lock().unwrap().seq.cache.len(), read);
        }
        let r1 = ask(&mut e, &sh, &p1, &[]);
        assert_eq!(r1.cache_n, 5 * BATCH);
        same(&r1, &full(&mut f, &fsh, &p1, &[]));

        // In the next turn, whose message is then changed: from the start of the turn before it.
        let p2 = next_turn(&p1, &r1.text[10..], &"bca".repeat(100));
        let turn = e.tokenizer.encode(&p1, true, true).len() - 3; // the last marker
        assert_eq!(leave(&mut e, &sh, &p2, 2).timings.prompt_n, turn + 2 * BATCH);
        let p2 = next_turn(&p1, &r1.text[10..], "cab");
        let r2 = ask(&mut e, &sh, &p2, &[]);
        assert_eq!(r2.cache_n, turn);
        same(&r2, &full(&mut f, &fsh, &p2, &[]));

        // In another chat: the one before it comes back from host memory.
        assert_eq!(leave(&mut e, &sh, &long("ponm"), 2).timings.prompt_n, 2 * BATCH);
        let p3 = next_turn(&p2, &r2.text, "bca");
        let r3 = ask(&mut e, &sh, &p3, &[]);
        assert!(r3.cache_n >= r2.seq.cache.len() - 1, "cache {}", r3.cache_n);
        same(&r3, &full(&mut f, &fsh, &p3, &[]));
    }
}

#[test]
fn a_prompt_is_read_as_before_when_its_client_stays() {
    for mtp in [false, true] {
        let (mut e, sh) = engine(&format!("stays-{mtp}"), mtp);
        let p = format!("{START}{}<|im_end|>{START}op", "abcd".repeat(150));
        let r = ask(&mut e, &sh, &p, &[]);
        let batches = std::mem::take(&mut sh.lock().unwrap().batches);
        e.clear_kv();
        assert_eq!(leave(&mut e, &sh, &p, usize::MAX).text, r.text);
        assert_eq!(sh.lock().unwrap().batches, batches);
        // `generate` does not ask during the prompt: it ends at the first token.
        e.clear_kv();
        let one = e.generate(&request(&p, &[]), |_, _| false).unwrap();
        assert_eq!((one.finish_reason, one.timings.prompt_n), (FinishReason::Cancelled, 605));
        assert!(!one.tokens.is_empty());
    }
}
