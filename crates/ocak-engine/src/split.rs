//! One model on several cards (`--gpus`): each computes a range of the layers and hands the residual stream over through
//! system RAM. See `docs/DESIGN-multi-gpu.md`.

use crate::config::{BothWays, ModelConfig};
use crate::engine::{kv_budget_margin, plan_memory, BackendKind, MemPlan};
use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::fit::{DenseLayout, FitReport, FreeMem, Verdict};
use crate::qwen4_vk::Qwen4VkExec;
use crate::vk_exec::{ImageRows, Verified, VkExec};
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, VkContext, VkDeviceInfo, WType};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

/// Weights a card reads from its VRAM per second, where only the relation to host memory matters.
const VRAM_RATE: f64 = 300e9;
/// The same for weights that stay in host memory.
const HOST_RATE: f64 = 14e9;
/// What another card costs per token: the hand-over, and that every card idles, and clocks down, while another works.
const EXTRA_CARD: f64 = 1e-3;

/// What a card gives that is not the last one: only its rows.
const NOTHING: Out = Out {
    logits: false,
    hidden: false,
};

/// `OCAK_SPLIT_OVERLAP=0`: the cards take turns on prompts too.
fn overlap_on() -> bool {
    std::env::var("OCAK_SPLIT_OVERLAP").as_deref() != Ok("0")
}

/// The cards of `--gpus`, in this order. `None`: one card, as without the option.
fn listed_cards() -> Result<Option<Vec<VkDeviceInfo>>, EngineError> {
    let Some(list) = crate::gpu_list() else { return Ok(None) };
    let devs = VkContext::list_devices().map_err(|e| EngineError::Backend(e.to_string()))?;
    let cards = pick_cards(&devs, &list).map_err(EngineError::Backend)?;
    if let [one] = &cards[..] {
        ocak_vk::set_preferred_gpu(Some(one.index.to_string()));
    }
    Ok((cards.len() > 1).then_some(cards))
}

fn pick_cards(devs: &[VkDeviceInfo], list: &str) -> Result<Vec<VkDeviceInfo>, String> {
    if list.eq_ignore_ascii_case("all") {
        return Ok(devs.iter().filter(|d| d.discrete).cloned().collect());
    }
    list.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let i = VkContext::resolve_device_index(devs, Some(s))
                .map_err(|e| format!("--gpus: {}", e.to_string().replace("OCAK_GPU", "OCAK_GPUS")))?;
            Ok(devs[i].clone())
        })
        .collect()
}

/// `--gpu-split 3,1`: the share of the layers for each card.
fn shares(text: &str, cards: usize) -> Result<Option<Vec<f64>>, String> {
    let text = text.trim();
    if text.is_empty() || text.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let v: Vec<f64> = text
        .split(',')
        .map(|s| s.trim().parse().ok().filter(|x: &f64| x.is_finite() && *x >= 0.0))
        .collect::<Option<_>>()
        .ok_or_else(|| format!("--gpu-split: {text:?} is not a list of numbers such as 3,1"))?;
    if v.len() != cards || v.iter().sum::<f64>() <= 0.0 {
        return Err(format!(
            "--gpu-split: {text:?} needs one number for each of the {cards} cards in --gpus"
        ));
    }
    Ok(Some(v))
}

fn is_qwen4(cfg: &ModelConfig) -> bool {
    cfg.arch == "qwen4exp"
}

/// Why this model has to stay on one card.
fn one_card_only(cfg: &ModelConfig) -> Option<&'static str> {
    if cfg.spec().custom_exec && !is_qwen4(cfg) {
        Some("this kind of model cannot be split yet")
    } else if cfg.n_layer != cfg.n_layer_phys || cfg.mhc.is_some() {
        Some("its layers run several times")
    } else if cfg.per_layer_dim > 0 || cfg.first_kv_reader() < cfg.n_layer {
        Some("its last layers read what the first ones wrote")
    } else if cfg.canvas.is_some() || cfg.both_ways != BothWays::No {
        Some("it does not read its text in one direction")
    } else {
        None
    }
}

/// Free memory of `d`, as `placement_free_vram` reads it for the selected card.
fn free_on(d: &VkDeviceInfo) -> u64 {
    if d.vendor_id == 0x1002 {
        let tel = ocak_sysfs::amdgpu::amd_gpu_at(d.pci.as_deref()).map(|g| g.telemetry());
        if let Some(t) = tel.filter(|t| t.vram_total_bytes > 0) {
            return t.effective_free_bytes();
        }
    }
    let free = d.vram_free.unwrap_or_else(|| d.vram_bytes.saturating_sub(768 << 20));
    if d.discrete {
        free
    } else {
        crate::gpu_mem::clamp_to_host(free)
    }
}

/// What a card keeps free for itself.
fn margin(d: &VkDeviceInfo) -> u64 {
    kv_budget_margin(Some(d.vram_bytes), d.discrete, !d.discrete, false)
}

/// Free memory of several cards as if they were one: less the margin of each but the first, and less what is left over
/// where the next layer (up to `largest` bytes) does not fit any more. `cards`: free memory and margin.
fn together(cards: &[(u64, u64)], largest: u64) -> u64 {
    let lost: u64 = cards.iter().skip(1).map(|c| c.1 + largest).sum();
    cards.iter().map(|c| c.0).sum::<u64>().saturating_sub(lost)
}

/// The cards an estimate can count on besides the selected one.
pub(crate) struct Cards {
    /// Free memory and margin of each.
    mem: Vec<(u64, u64)>,
    largest_card: u64,
    /// `--gpus` lists them; otherwise they are only there.
    listed: bool,
}

/// The cards of `--gpus`, else every discrete one; `None` when that is just one.
pub(crate) fn cards_here() -> Option<Cards> {
    let devs = VkContext::list_devices().ok()?;
    let list = crate::gpu_list();
    let cards = pick_cards(&devs, list.as_deref().unwrap_or("all")).ok()?;
    let mem = cards.iter().map(|d| {
        let twins = cards.iter().filter(|o| o.index == d.index).count() as u64;
        (free_on(d) / twins, margin(d))
    });
    (cards.len() > 1).then(|| Cards {
        mem: mem.collect(),
        largest_card: cards.iter().map(|d| d.vram_bytes).max().unwrap_or(0),
        listed: list.is_some(),
    })
}

/// The estimate `one` for a single card, with what several cards change about it: the estimate for all of them when
/// `--gpus` lists them, a hint when they are only there.
pub(crate) fn assess_cards(g: &GgufFile, ctx: usize, free: FreeMem, mut one: FitReport, cards: &Cards) -> Result<FitReport, EngineError> {
    let cfg = ModelConfig::from_gguf(g)?;
    let more_room = !matches!(one.verdict, Verdict::Fits | Verdict::Cpu);
    if one.backend != "vulkan" || !more_room || one_card_only(&cfg).is_some() {
        return Ok(one);
    }
    let vram = together(&cards.mem, DenseLayout::new(g, &cfg, None, 0).largest_layer());
    let all = FreeMem {
        vram: Some(vram),
        vram_total: Some(cards.largest_card),
        uma: false,
        shared: false,
        ..free
    };
    let mut wide = crate::fit::assess(g, BackendKind::Vulkan, ctx, all)?;
    if cards.listed {
        wide.notes
            .push(format!("divided over the {} GPUs of --gpus (experimental)", cards.mem.len()));
        return Ok(wide);
    }
    // Less than a layer or two more is not worth the hand-over between the cards.
    let gain = vram.saturating_sub(one.free_vram.unwrap_or(0));
    if wide.verdict == Verdict::Fits {
        one.notes
            .push("it would fit in the VRAM of all GPUs of this PC together: try `--gpus all` (experimental)".into());
    } else if gain > 2 << 30 && wide.verdict != Verdict::TooBig {
        one.notes
            .push("more of it would be in VRAM with all GPUs of this PC together: try `--gpus all` (experimental)".into());
    }
    Ok(one)
}

/// What the division needs to know of a card.
#[derive(Clone, Copy, Debug)]
struct Card {
    free: u64,
    /// Kept free next to weights and KV cache.
    reserve: u64,
    /// Weight bytes it reads from its VRAM per second.
    rate: f64,
}

/// What a layer takes.
#[derive(Clone, Copy, Debug, Default)]
struct Layer {
    /// Weights a token uses, all in all.
    dense: u64,
    /// Routed experts, of which a token uses the part `Model::used`.
    experts: u64,
    kv: u64,
}

struct Model {
    layers: Vec<Layer>,
    /// Tables of the first card, and of the last one.
    first: u64,
    last: u64,
    /// Those of a card that is both.
    both: u64,
    used: f64,
}

impl Model {
    fn new(g: &GgufFile, cfg: &ModelConfig, plan: &MemPlan) -> Self {
        let n = cfg.n_layer;
        let mut layers = vec![Layer::default(); n];
        let kv = |i: usize| DenseLayout::of_layers(g, cfg, plan.swa_plan.as_ref(), plan.n_pages, i..i + 1).kv_bytes();
        for (i, l) in layers.iter_mut().enumerate() {
            l.kv = kv(i);
        }
        let (mut first, mut last, mut both) = (0, 0, 0);
        // An MTP head comes after the layers, and has a KV cache like the last one. It runs on the last card.
        let drafts = std::env::var_os("OCAK_DISABLE_MTP").is_none();
        if drafts && g.tensors.iter().any(|t| t.name.starts_with(&format!("blk.{n}."))) {
            last += layers[n - 1].kv;
        }
        for t in &g.tensors {
            if let Some((i, name)) = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
                if let Some(l) = i.parse().ok().and_then(|i: usize| layers.get_mut(i)) {
                    if name.contains("_exps.") {
                        l.experts += t.n_bytes;
                    } else {
                        l.dense += t.n_bytes;
                    }
                } else if drafts && !name.contains("_exps.") {
                    last += t.n_bytes;
                }
                continue;
            }
            for (sum, span) in [(&mut first, 0..n - 1), (&mut last, 1..n), (&mut both, 0..n)] {
                if crate::fit::table_on_card(cfg, &t.name, &span) && !crate::fit::table_in_host(cfg, t, &span) {
                    *sum += t.n_bytes;
                }
            }
        }
        Self {
            layers,
            first,
            last,
            both,
            used: cfg.moe.map_or(1.0, |m| m.n_used as f64 / m.n_expert.max(1) as f64),
        }
    }

    /// Qwen4 with caches for `ctx` tokens: `Qwen4VkExec` has the token tables in system RAM and an MTP head in a file of
    /// its own. `None` for a file without its sizes.
    fn qwen4(g: &Arc<GgufFile>, cfg: &ModelConfig, ctx: usize) -> Option<Self> {
        let n = crate::qwen4_exec::main_layers(g)?;
        let of = |span| crate::qwen4_exec::Qwen4Mem::of_layers(g, 1024, span);
        let layers = (0..n)
            .map(|i| {
                // Layer 0 to n - 2 alone have no output tables, which the last one takes with it.
                let m = of(i..i + 1)?;
                Some(Layer {
                    dense: m.dense,
                    experts: m.experts,
                    kv: (ctx as u64 / 16 + 1) * m.page_bytes,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let last = crate::qwen4_vk::mtp_vram(g);
        Some(Self {
            layers,
            first: 0,
            last,
            both: last,
            used: cfg.moe.map_or(1.0, |m| m.n_used as f64 / m.n_expert.max(1) as f64),
        })
    }

    /// Bytes that do not fit when `card` takes `span`.
    fn over(&self, card: &Card, span: &Range<usize>) -> u64 {
        let tables = match (span.start == 0, span.end == self.layers.len()) {
            (true, true) => self.both,
            (true, false) => self.first,
            (false, true) => self.last,
            (false, false) => 0,
        };
        let own: u64 = self.layers[span.clone()].iter().map(|l| l.dense + l.experts + l.kv).sum();
        (tables + own + card.reserve).saturating_sub(card.free)
    }

    /// Seconds per token of `card` with `span`, roughly.
    fn cost(&self, card: &Card, span: &Range<usize>) -> f64 {
        if span.is_empty() {
            return 0.0;
        }
        let ls = &self.layers[span.clone()];
        let (dense, experts) = ls.iter().fold((0, 0), |(d, e), l| (d + l.dense, e + l.experts));
        let over = self.over(card, span);
        // Experts go to host memory first. Only the used ones are read from there, and the more of them are in VRAM, the
        // more often the caches have them.
        let (cold, rest) = (over.min(experts) as f64, over.saturating_sub(experts) as f64);
        let missed = cold * self.used * (cold / experts.max(1) as f64);
        (dense as f64 + experts as f64 * self.used) / card.rate + (missed + rest) / HOST_RATE + EXTRA_CARD
    }

    /// The cheapest division: a range of layers for every card, in order, some of them empty.
    fn divide(&self, cards: &[Card]) -> Vec<Range<usize>> {
        let n = self.layers.len();
        // best[c][l]: the first `l` layers on the first `c` cards, as (cost, where card `c - 1` starts).
        let mut best = vec![vec![(f64::INFINITY, 0); n + 1]; cards.len() + 1];
        best[0][0].0 = 0.0;
        for (c, card) in cards.iter().enumerate() {
            for end in 0..=n {
                // With equal costs the cards listed first take the layers.
                for start in (0..=end).rev() {
                    let cost = best[c][start].0 + self.cost(card, &(start..end));
                    if cost < best[c + 1][end].0 {
                        best[c + 1][end] = (cost, start);
                    }
                }
            }
        }
        let mut end = n;
        let mut spans = vec![0..0; cards.len()];
        for c in (0..cards.len()).rev() {
            let start = best[c + 1][end].1;
            spans[c] = start..end;
            end = start;
        }
        spans
    }

    /// MoE layers at the end of `span` whose experts have to stay in host memory.
    fn host_experts(&self, card: &Card, span: &Range<usize>) -> usize {
        let mut over = self.over(card, span);
        let mut n = 0;
        for l in self.layers[span.clone()].iter().rev().take_while(|l| l.experts > 0) {
            if over == 0 {
                break;
            }
            over = over.saturating_sub(l.experts);
            n += 1;
        }
        n
    }
}

/// `shares` of `n` layers; every card with a share gets at least one while there are enough.
fn divide_by_shares(n: usize, shares: &[f64]) -> Vec<Range<usize>> {
    let total: f64 = shares.iter().sum();
    let (mut spans, mut start, mut sum) = (Vec::new(), 0, 0.0);
    for (i, s) in shares.iter().enumerate() {
        sum += s;
        let later = shares[i + 1..].iter().filter(|s| **s > 0.0).count();
        let end = (sum / total * n as f64).round() as usize;
        let end = if *s > 0.0 {
            end.max(start + 1).min(n.saturating_sub(later)).max(start)
        } else {
            start
        };
        spans.push(start..end);
        start = end;
    }
    spans
}

/// How fast `ctx` reads weights: the best of a few rounds over 300 MB of them, more than any GPU's cache holds, after
/// some to raise the clock.
fn measure(ctx: &Arc<VkContext>) -> Option<f64> {
    const K: u32 = 4096;
    const M: u32 = 16384;
    let bytes = (K / 256 * 144) as u64 * M as u64;
    let mats = (0..8)
        .map(|_| ctx.create_device_buffer(bytes).ok().filter(|b| ctx.zero_buffer(b).is_ok()))
        .collect::<Option<Vec<_>>>()?;
    let x = ctx.create_device_buffer(K as u64 * 4).ok()?;
    ctx.zero_buffer(&x).ok()?;
    let y = ctx.create_device_buffer(M as u64 * 4).ok()?;
    let begin = Instant::now();
    let mut secs = f64::MAX;
    for i in 0.. {
        let mut rec = ctx.try_begin().ok()?;
        for w in &mats {
            rec.qmv(WType::Q4K, w, 0, &x, 0, &y, 0, K, M);
            rec.barrier();
        }
        let t0 = Instant::now();
        rec.finish_and_wait().ok()?;
        secs = secs.min(t0.elapsed().as_secs_f64());
        if i >= 8 && begin.elapsed().as_millis() > 60 {
            break;
        }
    }
    Some((mats.len() as u64 * bytes) as f64 / secs)
}

struct PartPlan {
    card: usize,
    ctx: Arc<VkContext>,
    layers: Range<usize>,
    host_experts: usize,
}

pub(crate) struct SplitPlan {
    pub mem: MemPlan,
    parts: Vec<PartPlan>,
}

impl SplitPlan {
    /// The number of the card that computes the output; the drafters use its tables.
    pub(crate) fn last_card(&self) -> usize {
        self.parts.last().expect("a split has parts").card
    }
}

/// The division of this model over the cards of `--gpus`; `None` for a model that goes to one card (then that card is
/// the preferred one from here on). `--gpu-split` is not meant for a draft model (`is_draft`).
pub(crate) fn plan(
    g: &Arc<GgufFile>,
    cfg: &ModelConfig,
    backend: BackendKind,
    max_ctx: usize,
    kv_pages: usize,
    is_draft: bool,
) -> Result<Option<SplitPlan>, EngineError> {
    if !matches!(backend, BackendKind::Vulkan) {
        return Ok(None);
    }
    let Some(cards) = listed_cards()? else { return Ok(None) };
    // What is not split runs on the first card.
    ocak_vk::set_preferred_gpu(Some(cards[0].index.to_string()));
    let given = if is_draft {
        String::new()
    } else {
        std::env::var("OCAK_GPU_SPLIT").unwrap_or_default()
    };
    let given = shares(&given, cards.len()).map_err(EngineError::Backend)?;
    if g.get_str("ocak.experts_sidecar").is_some() {
        eprintln!(
            "ocak: {} runs on one card, {}: split backbone files run on one card",
            cfg.arch, cards[0].name
        );
        return Ok(None);
    }
    if let Some(why) = one_card_only(cfg) {
        eprintln!("ocak: {} runs on one card, {}: {why}", cfg.arch, cards[0].name);
        return Ok(None);
    }
    let be = |e: ocak_vk::VkError| EngineError::Backend(e.to_string());
    let ctxs = cards
        .iter()
        .map(|d| VkContext::new_on(d.index).map_err(be))
        .collect::<Result<Vec<_>, _>>()?;
    let same = cards.iter().all(|d| d.name == cards[0].name);
    let mut infos: Vec<Card> = Vec::new();
    for (d, ctx) in cards.iter().zip(&ctxs) {
        // The same card listed twice (for tests) shares its memory.
        let twins = cards.iter().filter(|o| o.index == d.index).count() as u64;
        infos.push(Card {
            free: free_on(d) / twins,
            reserve: 0,
            rate: if same { VRAM_RATE } else { measure(ctx).unwrap_or(VRAM_RATE) },
        });
    }
    // The context is planned as if the cards were one, less what each needs for itself and what is left over where a
    // layer does not fit any more.
    let qwen4 = is_qwen4(cfg).then(|| Model::qwen4(g, cfg, max_ctx.min(32768))).flatten();
    let largest = match &qwen4 {
        Some(m) => m.layers.iter().map(|l| l.dense).max().unwrap_or(0),
        None => DenseLayout::new(g, cfg, None, 0).largest_layer(),
    };
    let all: Vec<_> = infos.iter().zip(&cards).map(|(c, d)| (c.free, margin(d))).collect();
    let free = together(&all, largest);
    let widest = cards.iter().map(|d| d.vram_bytes).max().unwrap_or(0);
    let mut mem = plan_memory(g, cfg, backend, max_ctx, kv_pages, Some(free), Some((widest, true)), false)?;
    if mem.max_ctx < max_ctx.min(cfg.n_ctx_train) {
        eprintln!(
            "ocak: requested max_ctx {max_ctx} does not fit on these cards; using {}",
            mem.max_ctx
        );
    }
    // Qwen4's executor plans each card's experts itself, with this much for its scratch, staging and margin.
    let scratch = qwen4.as_ref().and_then(|_| crate::qwen4_exec::Qwen4Mem::from_gguf(g, 1024));
    let scratch = scratch.map(|m| m.scratch + (768 << 20));
    let model = match qwen4 {
        Some(m) => m,
        None => Model::new(g, cfg, &mem),
    };
    for (c, d) in infos.iter_mut().zip(&cards) {
        c.reserve = margin(d);
        if let Some(s) = scratch {
            c.reserve = c.reserve.max(s);
        } else if cfg.moe.is_some() {
            // Prompts need room to copy the experts from host memory.
            c.reserve = c.reserve.max(1 << 30);
        }
    }
    let spans = match &given {
        Some(s) => divide_by_shares(cfg.n_layer, s),
        None => model.divide(&infos),
    };
    let own_plan = scratch.is_some();
    let used: Vec<usize> = (0..cards.len()).filter(|&i| !spans[i].is_empty()).collect();
    if let [one] = used[..] {
        eprintln!(
            "ocak: the model fits on {}, which is faster than a split (--gpu-split divides it all the same)",
            cards[one].name
        );
        ocak_vk::set_preferred_gpu(Some(cards[one].index.to_string()));
        return Ok(None);
    }
    eprintln!("ocak: one model on {} cards (experimental):", used.len());
    let mut parts = Vec::new();
    for (i, (d, ctx)) in cards.iter().zip(ctxs).enumerate() {
        let span = spans[i].clone();
        if span.is_empty() {
            eprintln!("ocak:   [{}] {}: not needed", d.index, d.name);
            continue;
        }
        let host_experts = if cfg.moe.is_some() && !own_plan {
            model.host_experts(&infos[i], &span)
        } else {
            0
        };
        let bytes: u64 = model.layers[span.clone()].iter().map(|l| l.dense + l.experts).sum();
        eprintln!(
            "ocak:   [{}] {}: layers {}-{} ({:.1} GiB, {:.1} GiB free{}){}",
            d.index,
            d.name,
            span.start,
            span.end - 1,
            bytes as f64 / (1u64 << 30) as f64,
            infos[i].free as f64 / (1u64 << 30) as f64,
            if same {
                String::new()
            } else {
                format!(", reads {:.0} GB/s", infos[i].rate / 1e9)
            },
            if host_experts > 0 {
                format!(", the experts of {host_experts} in system RAM")
            } else {
                String::new()
            }
        );
        parts.push(PartPlan {
            card: d.index,
            ctx,
            layers: span,
            host_experts,
        });
    }
    if !own_plan {
        mem.n_cpu_moe = parts.iter().map(|p| p.host_experts).sum();
    }
    Ok(Some(SplitPlan { mem, parts }))
}

/// A token table: its card, buffer, type, columns and rows.
pub(crate) type Table = (Arc<VkContext>, Arc<Buffer>, WType, u32, u32);

/// An executor that can compute a range of a model's layers, as one card of a `SplitExec`.
pub(crate) trait Part: Executor {
    /// Verifies drafts: `tokens` are the current token and the drafts after it, as many as `can_verify` takes.
    /// `rows` as for `run_part`; what every card but the last returns is empty, its rows are in `hand_over`.
    fn run_verify(
        &mut self,
        tokens: &[u32],
        rows: Option<&[f32]>,
        pos0: usize,
        page_table: &[u32],
        greedy: bool,
    ) -> Result<Option<Verified>, EngineError>;
    /// Whether these are rows of a picture or sound for this model.
    fn check_image(&self, embds: &[&[f32]], deepstack: &[Vec<&[f32]>], rope: &[[i32; 3]]) -> Result<(), EngineError>;
    /// How many of an image's `n` rows `run_image` takes at once; a block that looks both ways must be one batch.
    fn image_rows(&self, n: usize) -> Result<usize, EngineError>;
    /// The rows `part` of an image, which starts at `pos0`, through this card's layers; `rows` as for `run_part`.
    /// `out` is for the image's last row.
    fn run_image(
        &mut self,
        img: &ImageRows<'_>,
        part: Range<usize>,
        rows: Option<&[f32]>,
        pos0: usize,
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError>;
    /// Whether an image's rows have the positions of a text; other models take a lone row by `forward_image_embd`.
    fn linear_images(&self) -> bool;
    /// Whether `run_slots` can take these sequences in one step: there is room for the rows, and a hybrid model has a
    /// state for each of them.
    fn takes_slots(&self, slots: &[SlotStep<'_>]) -> bool;
    /// One token of each of several sequences: `Executor::forward_multi_slot` on this card's layers. `rows` as for
    /// `run_part`, one row per sequence; every card but the last returns no logits, its rows are in `hand_over`.
    fn run_slots(&mut self, slots: &[SlotStep<'_>], rows: Option<&[f32]>) -> Result<Option<Vec<Vec<f32>>>, EngineError>;
    /// Whether this card has the token table; the last one does when it is the output matrix too.
    fn has_token_table(&self) -> bool {
        false
    }
    /// Whether this card has layer `layer`, for `set_layer_taps`.
    fn has_layer(&self, _layer: usize) -> bool {
        false
    }
    /// The token table and its card, for a drafter: buffer, type, columns, rows.
    fn token_table(&self) -> Option<Table> {
        None
    }
    /// Runs this card's layers for `tokens` at `pos`, one batch. The first card starts from the tokens, the others from
    /// `rows`: what the card before left in `hand_over`. `out` and `argmax` are for the last card.
    fn run_part(
        &mut self,
        tokens: &[u32],
        rows: Option<&[f32]>,
        pos: usize,
        page_table: &[u32],
        out: Out,
        argmax: bool,
    ) -> Result<Option<u32>, EngineError>;
    /// `run_part` for a prompt's batch on the last card; `collect` gets the last `tail` hidden rows and empty ones before.
    #[allow(clippy::too_many_arguments)]
    fn run_last(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos: usize,
        page_table: &[u32],
        out: Out,
        collect: Option<&mut Vec<Vec<f32>>>,
        tail: usize,
    ) -> Result<(), EngineError>;
    /// `forward_batch_logits` for one batch, on the last card.
    fn part_logits(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos: usize,
        page_table: &[u32],
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError>;
    /// The residual stream after this card's last layer, a row per token of the last batch.
    fn hand_over(&mut self) -> &mut Vec<f32>;
    /// Rows for the next prompt batch at `pos`.
    fn batch_rows(&self, pos: usize) -> usize;
    /// The name of the card.
    fn device_name(&self) -> String;
    /// Whether this card keeps the KV cache of KV layer `layer`, for `export_kv_page`.
    fn has_kv(&self, _layer: usize) -> bool {
        false
    }
    /// Whether `run_verify` takes `n` tokens now.
    fn can_verify(&mut self, n: usize) -> bool;
    /// Whether steps can pick the most likely token on the card (`argmax`).
    fn has_argmax(&self) -> bool {
        true
    }
    /// A prompt of `tokens` tokens begins; `failed` when it ended with an error.
    fn begin_prompt(&mut self, _tokens: usize) -> Result<(), EngineError> {
        Ok(())
    }
    fn prompt_failed(&mut self) {}
}

/// One executor per card, run one after the other.
pub(crate) struct SplitExec<P> {
    parts: Vec<P>,
    /// For every layer tap of the drafter: the part that has it, and its place among that part's taps.
    taps: Vec<(usize, usize)>,
    times: Option<Times>,
}

/// `OCAK_SPLIT_TIMING=1`: how long each card takes for a step (a token, or a token with drafts).
struct Times {
    secs: Vec<f64>,
    steps: u32,
}

/// A batch of a prompt on its way to the next card: its tokens and the rows the card before made of them.
struct Batch {
    range: Range<usize>,
    rows: Vec<f32>,
}

impl Times {
    const EVERY: u32 = 64;

    fn step_done(&mut self) {
        self.steps += 1;
        if self.steps == Self::EVERY {
            let ms: Vec<String> = self.secs.iter().map(|s| format!("{:.1}", s * 1e3 / Self::EVERY as f64)).collect();
            eprintln!("ocak: ms per step on each card: {}", ms.join(" + "));
            self.secs.fill(0.0);
            self.steps = 0;
        }
    }
}

impl SplitExec<VkExec> {
    pub(crate) fn new(g: &Arc<GgufFile>, cfg: &ModelConfig, plan: SplitPlan) -> Result<Self, EngineError> {
        let mem = plan.mem;
        let parts: Vec<VkExec> = plan
            .parts
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                // On Windows the pages of the file that the cards before have read do not count as available, and an
                // integrated GPU would find no room for its layers.
                if i > 0 && p.ctx.is_integrated() {
                    ocak_gguf::coldread::release_mapped();
                }
                VkExec::new_part(
                    Some(p.ctx),
                    Arc::clone(g),
                    cfg.clone(),
                    mem.n_pages,
                    p.host_experts,
                    mem.swa_plan.clone(),
                    p.layers,
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self::of(parts))
    }
}

impl SplitExec<Qwen4VkExec> {
    pub(crate) fn qwen4(g: &Arc<GgufFile>, max_ctx: usize, plan: SplitPlan) -> Result<Self, EngineError> {
        let mut parts = Vec::new();
        for p in plan.parts {
            parts.push(Qwen4VkExec::new_part(p.ctx, Arc::clone(g), max_ctx, Some(p.layers))?);
        }
        Ok(Self::of(parts))
    }
}

impl<P: Part> SplitExec<P> {
    fn of(parts: Vec<P>) -> Self {
        let times = (std::env::var("OCAK_SPLIT_TIMING").as_deref() == Ok("1")).then(|| Times {
            secs: vec![0.0; parts.len()],
            steps: 0,
        });
        Self {
            parts,
            taps: Vec::new(),
            times,
        }
    }

    fn last(&self) -> &P {
        self.parts.last().expect("a split has parts")
    }

    fn last_mut(&mut self) -> &mut P {
        self.parts.last_mut().expect("a split has parts")
    }

    /// Notes what card `i` took since `t0`; prompts (no `is_step`) do not count.
    fn note_time(&mut self, i: usize, is_step: bool, t0: Instant) {
        if let Some(t) = self.times.as_mut().filter(|_| is_step) {
            t.secs[i] += t0.elapsed().as_secs_f64();
            if i + 1 == t.secs.len() {
                t.step_done();
            }
        }
    }

    /// One batch through every card but the last; returns the rows that one starts from.
    /// `verify`: the tokens are drafts, which can be taken back.
    fn up_to_last(&mut self, tokens: &[u32], pos: usize, page_table: &[u32], verify: bool) -> Result<Vec<f32>, EngineError> {
        self.hand_through(verify || tokens.len() == 1, |p, rows| {
            if verify {
                p.run_verify(tokens, rows, pos, page_table, true)?;
            } else {
                p.run_part(tokens, rows, pos, page_table, NOTHING, false)?;
            }
            Ok(())
        })
    }

    fn step(&mut self, tokens: &[u32], pos: usize, page_table: &[u32], out: Out, argmax: bool) -> Result<Option<u32>, EngineError> {
        let rows = self.up_to_last(tokens, pos, page_table, false)?;
        let n = self.parts.len();
        let t0 = Instant::now();
        let r = self.parts[n - 1].run_part(tokens, Some(&rows), pos, page_table, out, argmax);
        self.note_time(n - 1, tokens.len() == 1, t0);
        *self.parts[n - 2].hand_over() = rows;
        r
    }

    /// `Part::run_verify` through all cards.
    fn verify(&mut self, tokens: &[u32], pos: usize, page_table: &[u32], greedy: bool) -> Result<Option<Verified>, EngineError> {
        if !self.parts.iter_mut().all(|p| p.can_verify(tokens.len())) {
            return Ok(None);
        }
        let rows = self.up_to_last(tokens, pos, page_table, true)?;
        let n = self.parts.len();
        let t0 = Instant::now();
        let r = self.parts[n - 1].run_verify(tokens, Some(&rows), pos, page_table, greedy);
        self.note_time(n - 1, true, t0);
        *self.parts[n - 2].hand_over() = rows;
        r
    }

    /// What `f(part, rows)` does on every card but the last; returns the rows that one starts from.
    fn hand_through(
        &mut self,
        is_step: bool,
        mut f: impl FnMut(&mut P, Option<&[f32]>) -> Result<(), EngineError>,
    ) -> Result<Vec<f32>, EngineError> {
        let mut rows: Option<Vec<f32>> = None;
        for i in 0..self.parts.len() - 1 {
            let t0 = Instant::now();
            f(&mut self.parts[i], rows.as_deref())?;
            self.note_time(i, is_step, t0);
            // Each card keeps a buffer: the one it was given goes back to the card before.
            let next = std::mem::take(self.parts[i].hand_over());
            if let (Some(r), Some(before)) = (rows.replace(next), i.checked_sub(1)) {
                *self.parts[before].hand_over() = r;
            }
        }
        Ok(rows.unwrap_or_default())
    }

    /// `f(part, rows, is_last)` on every card.
    fn through_all(
        &mut self,
        is_step: bool,
        mut f: impl FnMut(&mut P, Option<&[f32]>, bool) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let rows = self.hand_through(is_step, |p, rows| f(p, rows, false))?;
        let n = self.parts.len();
        let t0 = Instant::now();
        let r = f(&mut self.parts[n - 1], Some(&rows), true);
        self.note_time(n - 1, is_step, t0);
        *self.parts[n - 2].hand_over() = rows;
        r
    }

    /// A prompt: while a card works on a batch, the one before it does the next batch. Every card sees the same batches in
    /// the same order as one after the other. `collect`: the hidden rows from token `.1` on, empty ones before.
    fn prompt(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
        collect: Option<(&mut Vec<Vec<f32>>, usize)>,
    ) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.begin_prompt(tokens.len()))?;
        let r = self.run_prompt(tokens, pos0, page_table, out, collect);
        if r.is_err() {
            self.parts.iter_mut().for_each(|p| p.prompt_failed());
        }
        r
    }

    fn run_prompt(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
        mut collect: Option<(&mut Vec<Vec<f32>>, usize)>,
    ) -> Result<(), EngineError> {
        let n = self.parts.len();
        let timing = self.times.is_some();
        // Rows each card can take in its next batch.
        let limits: Vec<AtomicUsize> = self.parts.iter().map(|p| AtomicUsize::new(p.batch_rows(pos0))).collect();
        let next = |at: usize| {
            let rows = limits.iter().map(|l| l.load(Ordering::Relaxed)).min().unwrap_or(1).max(1);
            at..(at + rows).min(tokens.len())
        };
        let start = Instant::now();
        let mut last_card = |p: &mut P, b: &Batch| {
            let is_last = b.range.end == tokens.len();
            let out = Out {
                logits: is_last && out.logits,
                hidden: is_last && out.hidden,
            };
            let (all, from) = match &mut collect {
                Some((all, from)) if b.range.end > *from => (Some(&mut **all), *from),
                Some((all, _)) => {
                    all.resize_with(all.len() + b.range.len(), Vec::new);
                    (None, 0)
                }
                None => (None, 0),
            };
            let tail = b.range.end - from.max(b.range.start);
            p.run_last(&tokens[b.range.clone()], &b.rows, pos0 + b.range.start, page_table, out, all, tail)
        };
        if next(0).end == tokens.len() || !overlap_on() {
            let mut at = 0;
            while at < tokens.len() {
                // The limits of the cards change as they measure themselves.
                for (l, p) in limits.iter().zip(&self.parts) {
                    l.store(p.batch_rows(pos0 + at), Ordering::Relaxed);
                }
                let range = next(at);
                at = range.end;
                let rows = self.up_to_last(&tokens[range.clone()], pos0 + range.start, page_table, false)?;
                let b = Batch { range, rows };
                let r = last_card(&mut self.parts[n - 1], &b);
                *self.parts[n - 2].hand_over() = b.rows;
                r?;
            }
            return Ok(());
        }
        let (last, others) = self.parts.split_last_mut().expect("a split has parts");
        let mut busy = vec![0.0; n];
        let result = std::thread::scope(|s| {
            let mut from_before: Option<(mpsc::Receiver<Batch>, mpsc::Sender<Vec<f32>>)> = None;
            let mut cards = Vec::new();
            for (i, part) in others.iter_mut().enumerate() {
                let (send, recv) = mpsc::sync_channel::<Batch>(1);
                // The buffers of the rows go back and forth.
                let (give_back, used) = mpsc::channel::<Vec<f32>>();
                let input = from_before.replace((recv, give_back));
                let (limits, next) = (&limits, &next);
                cards.push(s.spawn(move || -> Result<f64, EngineError> {
                    let (mut at, mut secs) = (0, 0.0);
                    while at < tokens.len() {
                        let (range, rows) = match &input {
                            None => (next(at), None),
                            // The card before has failed and says why.
                            Some((recv, _)) => match recv.recv() {
                                Ok(b) => (b.range, Some(b.rows)),
                                Err(_) => break,
                            },
                        };
                        at = range.end;
                        let t0 = Instant::now();
                        let pos = pos0 + range.start;
                        part.run_part(&tokens[range.clone()], rows.as_deref(), pos, page_table, NOTHING, false)?;
                        secs += t0.elapsed().as_secs_f64();
                        limits[i].store(part.batch_rows(pos0 + at), Ordering::Relaxed);
                        if let (Some(rows), Some((_, give_back))) = (rows, &input) {
                            let _ = give_back.send(rows);
                        }
                        let rows = std::mem::replace(part.hand_over(), used.try_recv().unwrap_or_default());
                        if send.send(Batch { range, rows }).is_err() {
                            break;
                        }
                    }
                    Ok(secs)
                }));
            }
            let (recv, give_back) = from_before.expect("a split has two parts");
            let mut own = Ok(0.0);
            while let Ok(b) = recv.recv() {
                let t0 = Instant::now();
                if let Err(e) = last_card(last, &b) {
                    own = Err(e);
                    break;
                }
                own = own.map(|s| s + t0.elapsed().as_secs_f64());
                limits[n - 1].store(last.batch_rows(pos0 + b.range.end), Ordering::Relaxed);
                let _ = give_back.send(b.rows);
            }
            // Lets a card that waits to hand over its rows go on, after a failure here.
            drop((recv, give_back));
            for (i, c) in cards.into_iter().enumerate() {
                busy[i] = c.join().unwrap_or_else(|p| std::panic::resume_unwind(p))?;
            }
            busy[n - 1] = own?;
            Ok(())
        });
        if timing && result.is_ok() {
            let ms: Vec<String> = busy.iter().map(|s| format!("{:.0}", s * 1e3)).collect();
            eprintln!(
                "ocak: prompt of {} tokens in {:.0} ms; ms at work on each card: {}",
                tokens.len(),
                start.elapsed().as_secs_f64() * 1e3,
                ms.join(" + ")
            );
        }
        result
    }

    /// The prompt in batches that every card can take: `f(self, batch, position, is_last)`.
    fn batches(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        mut f: impl FnMut(&mut Self, &[u32], usize, bool) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let mut at = 0;
        while at < tokens.len() {
            let rows = self.parts.iter().map(|p| p.batch_rows(pos0 + at)).min().unwrap_or(1).max(1);
            let end = (at + rows).min(tokens.len());
            f(self, &tokens[at..end], pos0 + at, end == tokens.len())?;
            at = end;
        }
        Ok(())
    }

    fn part_of_kv(&self, layer: usize) -> Result<usize, EngineError> {
        self.parts
            .iter()
            .position(|p| p.has_kv(layer))
            .ok_or_else(|| EngineError::Backend(format!("no card has KV layer {layer}")))
    }
}

impl<P: Part> Executor for SplitExec<P> {
    fn name(&self) -> String {
        let names: Vec<String> = self.parts.iter().map(|p| p.device_name()).collect();
        format!("vulkan ({})", names.join(" + "))
    }

    fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        self.parts.iter().filter_map(|p| p.expert_cache_totals()).reduce(|a, b| a.plus(&b))
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.reset_recurrent())
    }

    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.step(&[token], pos, page_table, out, false).map(|_| ())
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        if !self.last().has_argmax() {
            return Ok(None);
        }
        let out = Out {
            logits: true,
            hidden: false,
        };
        self.step(&[token], pos, page_table, out, true)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.prompt(tokens, pos0, page_table, out, None)
    }

    fn forward_batch_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        self.batches(tokens, pos0, |s, batch, pos, _| {
            let rows = s.up_to_last(batch, pos, page_table, false)?;
            let n = s.parts.len();
            let r = s.parts[n - 1].part_logits(batch, &rows, pos, page_table, f);
            *s.parts[n - 2].hand_over() = rows;
            r
        })
    }

    fn collects_hiddens(&self) -> bool {
        self.last().collects_hiddens()
    }

    fn forward_batch_collect_hiddens(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        out: Out,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let mut all = Vec::new();
        let collect = self.collects_hiddens().then_some((&mut all, 0));
        self.prompt(tokens, pos0, page_table, out, collect)?;
        Ok(all)
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let both = Out {
            logits: true,
            hidden: true,
        };
        let mut all = Vec::with_capacity(tokens.len());
        let from = tokens.len().saturating_sub(tail.max(1));
        self.prompt(tokens, pos0, page_table, both, Some((&mut all, from)))?;
        Ok(all)
    }

    fn prefill_chunk_tokens(&self) -> usize {
        // A batch for every card, so that prompts in pieces keep all of them busy too.
        let batch = self.parts.iter().map(|p| p.prefill_chunk_tokens()).min().unwrap_or(1);
        batch * if overlap_on() { self.parts.len() } else { 1 }
    }

    fn snapshot_recurrent(&mut self) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.snapshot_recurrent())
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.restore_recurrent())
    }

    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.restore_recurrent_to(k))
    }

    fn max_verify_drafts(&self) -> usize {
        self.last().max_verify_drafts()
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        self.parts
            .iter_mut()
            .map(|p| p.reserve_verify_state(want_drafts))
            .min()
            .unwrap_or(0)
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        let v = self.verify(&tokens, pos0, page_table, false)?;
        Ok(v.and_then(|v| Some((v.logits.try_into().ok()?, v.hiddens.try_into().ok()?))))
    }

    fn forward_verify2_argmax(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        let v = self.verify(&tokens, pos0, page_table, true)?;
        Ok(v.and_then(|v| Some((v.best.try_into().ok()?, v.hiddens.try_into().ok()?))))
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self.verify(tokens, pos0, page_table, false)?.map(|v| (v.logits, v.hiddens)))
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self.verify(tokens, pos0, page_table, true)?.map(|v| (v.best, v.hiddens)))
    }

    /// The MTP head runs on the last card, next to the output matrix and the hidden states it starts from.
    fn mtp_gpu_shared(&self) -> Option<(Arc<VkContext>, Arc<Buffer>, WType, u32, u32)> {
        self.last().mtp_gpu_shared()
    }

    /// Those of the last card. The token table is on the first one, so unless it is the output matrix too, the last card
    /// gets a copy in host memory: a drafter only reads a few rows of it.
    fn dflash_gpu_shared(&self) -> Option<(Arc<VkContext>, Arc<Buffer>, WType, u32, u32, Arc<Buffer>, WType, u32, u32)> {
        let (ctx, out, ty, k, m) = self.last().mtp_gpu_shared()?;
        let (first, table, ety, ek, em) = self.parts[0].token_table()?;
        let embd = if self.last().has_token_table() {
            Arc::clone(&out)
        } else {
            match crate::dflash::copy_table(&first, &table, &ctx, false) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("ocak: no drafter: its copy of the token table failed: {e}");
                    return None;
                }
            }
        };
        Some((ctx, embd, ety, ek, em, out, ty, k, m))
    }

    fn set_tap_steps(&mut self, on: bool) {
        self.parts.iter_mut().for_each(|p| p.set_tap_steps(on));
    }

    fn set_layer_taps(&mut self, layers: &[usize], max_rows: usize) {
        let mut own = vec![Vec::new(); self.parts.len()];
        self.taps.clear();
        for &l in layers {
            let part = self.parts.iter().position(|p| p.has_layer(l)).expect("a layer of the model");
            self.taps.push((part, own[part].len()));
            own[part].push(l);
        }
        for (p, own) in self.parts.iter_mut().zip(own) {
            p.set_layer_taps(&own, max_rows);
        }
    }

    fn take_layer_taps(&mut self) -> Vec<f32> {
        let parts: Vec<Vec<f32>> = self.parts.iter_mut().map(|p| p.take_layer_taps()).collect();
        join_taps(&parts, &self.taps, self.last().hidden().len())
    }

    fn supports_recurrent_export(&self) -> bool {
        self.last().supports_recurrent_export()
    }

    /// The parts' states one after the other, each behind its length.
    fn export_recurrent(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        join_states(&mut self.parts, |p| p.export_recurrent())
    }

    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        join_states(&mut self.parts, |p| p.export_linear_state())
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let Some(states) = cut_states(data, self.parts.len()) else {
            return Ok(false);
        };
        for (p, s) in self.parts.iter_mut().zip(states) {
            if !p.import_linear_state(s)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn kv_capacity(&self) -> Option<usize> {
        self.parts.iter().filter_map(|p| p.kv_capacity()).min()
    }

    fn reserve_context(&mut self, tokens: usize, fresh: bool) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.reserve_context(tokens, fresh))
    }

    fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        self.parts.iter().filter_map(|p| p.idle_shrink_target()).max()
    }

    fn adapt_memory_pressure(&mut self) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.adapt_memory_pressure())
    }

    fn native_mtp(&self) -> bool {
        self.last().native_mtp()
    }

    fn mtp_hidden(&self) -> &[f32] {
        self.last().mtp_hidden()
    }

    fn mtp_draft(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        self.last_mut().mtp_draft(h, token, pos)
    }

    fn mtp_warm(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        self.last_mut().mtp_warm(hs, tokens, pos0)
    }

    /// On all cards or on none.
    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        for i in 0..self.parts.len() {
            let ok = self.parts[i].park_sequence(id, len);
            if !matches!(ok, Ok(true)) {
                self.drop_parked(id);
                return ok;
            }
        }
        Ok(true)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        for i in 0..self.parts.len() {
            let ok = self.parts[i].unpark_sequence(id);
            if !matches!(ok, Ok(true)) {
                self.drop_parked(id);
                return ok;
            }
        }
        Ok(true)
    }

    fn drop_parked(&mut self, id: usize) {
        self.parts.iter_mut().for_each(|p| p.drop_parked(id));
    }

    fn parked_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.parked_bytes()).sum()
    }

    fn import_recurrent(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        let Some(states) = cut_states(data, self.parts.len()) else {
            return Ok(false);
        };
        for (p, s) in self.parts.iter_mut().zip(states) {
            if !p.import_recurrent(s)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn forward_multi_slot(&mut self, slots: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        // Every card has to take the step before the first one starts it.
        if slots.is_empty() || self.parts.iter().any(|p| !p.takes_slots(slots)) {
            return Ok(None);
        }
        let mut logits = None;
        self.through_all(true, |p, rows, _| {
            logits = p.run_slots(slots, rows)?;
            Ok(())
        })?;
        Ok(logits)
    }

    fn supports_hybrid_slots(&self) -> bool {
        self.last().supports_hybrid_slots()
    }

    /// On all cards or on none.
    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        for i in 0..self.parts.len() {
            let ok = self.parts[i].slot_state_alloc(id);
            if !matches!(ok, Ok(true)) {
                self.parts[..i].iter_mut().for_each(|p| p.slot_state_free(id));
                return ok;
            }
        }
        Ok(true)
    }

    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.slot_state_save(id))
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.slot_state_load(id))
    }

    fn slot_state_free(&mut self, id: usize) {
        self.parts.iter_mut().for_each(|p| p.slot_state_free(id));
    }

    fn swa_plan(&self) -> Option<&crate::swa_pool::SwaPlan> {
        self.last().swa_plan()
    }

    fn set_swa_lease(&mut self, lease: usize) {
        self.parts.iter_mut().for_each(|p| p.set_swa_lease(lease));
    }

    fn can_copy_swa_ring(&self) -> bool {
        self.parts.iter().all(|p| p.can_copy_swa_ring())
    }

    fn copy_swa_ring(&mut self, from: usize, to: usize) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.copy_swa_ring(from, to))
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.parts.iter_mut().try_for_each(|p| p.set_rope_delta(delta))
    }

    fn export_kv_page(&self, layer: usize, page: u32, kv_dim: usize, out: &mut [f32]) -> Result<(), EngineError> {
        self.parts[self.part_of_kv(layer)?].export_kv_page(layer, page, kv_dim, out)
    }

    fn import_kv_page(&mut self, layer: usize, page: u32, kv_dim: usize, data: &[f32]) -> Result<(), EngineError> {
        let i = self.part_of_kv(layer)?;
        self.parts[i].import_kv_page(layer, page, kv_dim, data)
    }

    fn forward_embd(&mut self, embd: &[f32], pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.through_all(true, |p, rows, last| {
            p.forward_embd(rows.unwrap_or(embd), pos, page_table, if last { out } else { NOTHING })
        })
    }

    fn set_media_audio(&mut self, audio: bool) {
        self.parts.iter_mut().for_each(|p| p.set_media_audio(audio));
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.through_all(false, |p, rows, last| {
            let out = if last { out } else { NOTHING };
            p.forward_image_embd(rows.unwrap_or(embd), deepstack, pos, rope, page_table, out)
        })
    }

    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.last().check_image(embds, deepstack, rope)?;
        if let ([e], [d], [r], false) = (embds, deepstack, rope, self.last().linear_images()) {
            return self.forward_image_embd(e, d, pos0, *r, page_table, out);
        }
        let mut rows = usize::MAX;
        for p in &self.parts {
            rows = rows.min(p.image_rows(embds.len())?);
        }
        let img = ImageRows { embds, deepstack, rope };
        for at in (0..embds.len()).step_by(rows) {
            let part = at..(at + rows).min(embds.len());
            self.through_all(false, |p, rows, last| {
                let out = if last { out } else { NOTHING };
                p.run_image(&img, part.clone(), rows, pos0, page_table, out)
            })?;
        }
        Ok(())
    }

    fn cpu_share(&self) -> bool {
        self.parts.iter().any(|p| p.cpu_share())
    }

    fn logits(&self) -> &[f32] {
        self.last().logits()
    }

    fn hidden(&self) -> &[f32] {
        self.last().hidden()
    }
}

/// Puts the layer taps of all parts, `[rows, the part's taps, n_embd]` each, into the order of `taps`: for every tap its
/// part and its place there. Empty when a part has no or not as many rows.
fn join_taps(parts: &[Vec<f32>], taps: &[(usize, usize)], n_embd: usize) -> Vec<f32> {
    let widths: Vec<usize> = (0..parts.len())
        .map(|i| taps.iter().filter(|t| t.0 == i).count() * n_embd)
        .collect();
    let mut rows = parts.iter().zip(&widths).filter(|(_, &w)| w > 0).map(|(p, &w)| p.len() / w);
    let Some(n) = rows.next().filter(|&n| rows.all(|m| m == n)) else {
        return Vec::new();
    };
    let mut all = Vec::with_capacity(n * taps.len() * n_embd);
    for r in 0..n {
        for &(p, i) in taps {
            let at = r * widths[p] + i * n_embd;
            all.extend_from_slice(&parts[p][at..at + n_embd]);
        }
    }
    all
}

/// What `f` gives for the parts, one after the other, each behind its length.
fn join_states<P>(parts: &mut [P], f: impl Fn(&mut P) -> Result<Option<Vec<u8>>, EngineError>) -> Result<Option<Vec<u8>>, EngineError> {
    let mut all = Vec::new();
    for p in parts {
        let Some(state) = f(p)? else { return Ok(None) };
        all.extend_from_slice(&(state.len() as u64).to_le_bytes());
        all.extend_from_slice(&state);
    }
    Ok(Some(all))
}

/// Cuts what `join_states` made into its `n` states.
fn cut_states(mut data: &[u8], n: usize) -> Option<Vec<&[u8]>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let (len, rest) = data.split_first_chunk::<8>()?;
        let len = usize::try_from(u64::from_le_bytes(*len)).ok()?;
        v.push(rest.get(..len)?);
        data = &rest[len..];
    }
    data.is_empty().then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(n: usize, dense: u64, experts: u64, used: f64) -> Model {
        let gb = |x: u64| x << 20;
        Model {
            layers: vec![
                Layer {
                    dense: gb(dense),
                    experts: gb(experts),
                    kv: gb(20),
                };
                n
            ],
            first: 0,
            last: gb(400),
            both: gb(400),
            used,
        }
    }

    #[test]
    fn several_cards_count_less_than_their_sum() {
        assert_eq!(together(&[(12, 1), (8, 1), (8, 2)], 3), 28 - (1 + 3) - (2 + 3));
        assert_eq!(together(&[(12, 1)], 3), 12);
        assert_eq!(together(&[(2, 1), (1, 1)], 9), 0);
    }

    /// Needs a model that is larger than 12 GiB: skipped without it.
    #[test]
    fn estimates_mention_other_cards() {
        let Some(home) = std::env::var_os("HOME") else { return };
        let path = std::path::Path::new(&home).join("models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        let Ok(g) = GgufFile::open(&path) else { return };
        let gib = |n: u64| n << 30;
        let free = FreeMem {
            vram: Some(gib(11)),
            vram_total: Some(gib(12)),
            host: Some(gib(24)),
            ..Default::default()
        };
        let with = |second: u64, listed: bool| {
            let cards = Cards {
                mem: vec![(gib(11), 512 << 20), (gib(second), 512 << 20)],
                largest_card: gib(12),
                listed,
            };
            let one = crate::fit::assess(&g, BackendKind::Vulkan, 8192, free).unwrap();
            assert_eq!(one.verdict, Verdict::LayersInHost);
            assess_cards(&g, 8192, free, one, &cards).unwrap()
        };
        let hint = |r: &FitReport, text: &str| r.notes.iter().any(|n| n.contains(text) && n.contains("--gpus"));
        assert!(hint(&with(11, false), "would fit"));
        assert!(hint(&with(4, false), "more of it"));
        assert!(!hint(&with(1, false), ""));
        assert_eq!(with(11, false).verdict, Verdict::LayersInHost);
        assert_eq!(with(11, true).verdict, Verdict::Fits);
    }

    fn card(free_gib: f64, rate: f64) -> Card {
        Card {
            free: (free_gib * (1u64 << 30) as f64) as u64,
            reserve: 512 << 20,
            rate: rate * 1e9,
        }
    }

    #[test]
    fn a_model_that_fits_stays_on_the_fastest_card() {
        let m = model(32, 150, 0, 1.0);
        assert_eq!(m.divide(&[card(11.0, 300.0), card(11.0, 300.0)]), [0..32, 32..32]);
        assert_eq!(m.divide(&[card(11.0, 200.0), card(11.0, 500.0)]), [0..0, 0..32]);
    }

    #[test]
    fn a_large_model_fills_the_faster_card_first() {
        // 15 GiB of layers.
        let m = model(48, 320, 0, 1.0);
        let cards = [card(11.0, 500.0), card(11.0, 200.0)];
        let s = m.divide(&cards);
        assert_eq!(s[0].end, s[1].start);
        assert_eq!(s[1].end, 48);
        assert_eq!(m.over(&cards[0], &s[0]), 0);
        assert!(m.over(&cards[0], &(0..s[0].end + 1)) > 0, "the first card takes all it can: {s:?}");
        assert_eq!(m.over(&cards[1], &s[1]), 0);
        // A third card is not needed.
        let s = m.divide(&[card(11.0, 300.0), card(11.0, 300.0), card(11.0, 300.0)]);
        assert_eq!(s.iter().filter(|r| !r.is_empty()).count(), 2, "{s:?}");
    }

    #[test]
    fn experts_leave_the_card_only_as_far_as_needed() {
        let m = model(48, 30, 400, 0.0625);
        let cards = [card(8.0, 300.0), card(8.0, 300.0)];
        let s = m.divide(&cards);
        let host: Vec<usize> = s.iter().zip(&cards).map(|(r, c)| m.host_experts(c, r)).collect();
        assert!(
            host.iter().sum::<usize>() > 0 && host.iter().zip(&s).all(|(h, r)| *h < r.len()),
            "{s:?} {host:?}"
        );
        assert!(host[0].abs_diff(host[1]) <= 2, "equal cards share the lack of room: {s:?} {host:?}");
        let big = [card(16.0, 300.0), card(16.0, 300.0)];
        let s = m.divide(&big);
        assert_eq!(s.iter().zip(&big).map(|(r, c)| m.host_experts(c, r)).sum::<usize>(), 0);
    }

    #[test]
    fn shares_give_every_card_its_layers() {
        assert_eq!(divide_by_shares(32, &[3.0, 1.0]), [0..24, 24..32]);
        assert_eq!(divide_by_shares(32, &[1.0, 0.0, 1.0]), [0..16, 16..16, 16..32]);
        assert_eq!(divide_by_shares(32, &[1000.0, 1.0]), [0..31, 31..32]);
        assert_eq!(divide_by_shares(32, &[1.0, 1000.0]), [0..1, 1..32]);
        assert_eq!(divide_by_shares(3, &[1.0, 1.0, 1.0]), [0..1, 1..2, 2..3]);
        assert_eq!(shares("3, 1", 2).unwrap(), Some(vec![3.0, 1.0]));
        assert_eq!(shares("auto", 2).unwrap(), None);
        assert!(shares("3", 2).is_err() && shares("a,b", 2).is_err() && shares("-1,2", 2).is_err() && shares("0,0", 2).is_err());
    }

    #[test]
    fn cards_are_picked_by_number_and_name() {
        let dev = |index: usize, name: &str, discrete: bool| VkDeviceInfo {
            index,
            name: name.into(),
            vendor_id: 0x1002,
            subgroup_size: 32,
            vram_bytes: 12 << 30,
            vram_free: None,
            discrete,
            pci: None,
        };
        let devs = [dev(0, "RX 9070", true), dev(1, "Raphael iGPU", false), dev(2, "RX 6700 XT", true)];
        let pick = |l: &str| pick_cards(&devs, l).map(|v| v.iter().map(|d| d.index).collect::<Vec<_>>());
        assert_eq!(pick("2,0").unwrap(), [2, 0]);
        assert_eq!(pick("all").unwrap(), [0, 2]);
        assert_eq!(pick("6700, 9070").unwrap(), [2, 0]);
        assert!(pick("0,7").unwrap_err().contains("--gpus"));
    }

    #[test]
    fn taps_of_all_parts_come_in_the_drafters_order() {
        // Two rows of one number each per tap; the drafter wants layers 9, 1, 5, of which 1 and 5 are on the first part.
        let parts = [vec![1.0, 5.0, 1.5, 5.5], vec![], vec![9.0, 9.5]];
        let taps = [(2, 0), (0, 0), (0, 1)];
        assert_eq!(join_taps(&parts, &taps, 1), [9.0, 1.0, 5.0, 9.5, 1.5, 5.5]);
        assert!(join_taps(&[vec![1.0, 5.0], vec![], vec![9.0, 9.5]], &taps, 1).is_empty());
        assert!(join_taps(&parts, &[], 1).is_empty());
    }

    #[test]
    fn recurrent_states_are_cut_where_they_were_joined() {
        let mut all = Vec::new();
        for s in [&b"abc"[..], b"", b"defg"] {
            all.extend_from_slice(&(s.len() as u64).to_le_bytes());
            all.extend_from_slice(s);
        }
        assert_eq!(cut_states(&all, 3).unwrap(), [&b"abc"[..], b"", b"defg"]);
        assert!(cut_states(&all, 2).is_none() && cut_states(&all, 4).is_none() && cut_states(&all[..5], 1).is_none());
        assert!(cut_states(&u64::MAX.to_le_bytes(), 1).is_none());
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn cards_can_be_measured() {
        let ctx = VkContext::new().unwrap();
        let t0 = Instant::now();
        let r: Vec<f64> = (0..3).map(|_| measure(&ctx).unwrap() / 1e9).collect();
        eprintln!("{r:.0?} GB/s, {:?} each", t0.elapsed() / 3);
        assert!(
            r.iter().all(|x| (1.0..5000.0).contains(x) && (x / r[0] - 1.0).abs() < 0.15),
            "{r:?}"
        );
    }

    /// Two and three parts on the same card compute what the whole model does, bit for bit:
    /// `OCAK_SPLIT_MODEL=file.gguf cargo test --release -p ocak-engine split_matches -- --ignored --nocapture`.
    /// The model must fit in VRAM; nearly full, it needs `OCAK_PREFILL_CHUNK=128`, as its parts would use larger batches
    /// than the whole model, which round differently. For MoE models also with experts in host memory: `OCAK_SPLIT_HOST=n` layers.
    #[test]
    #[ignore = "needs a Vulkan GPU and a model"]
    fn split_matches_the_whole_model_bitwise() {
        let Ok(path) = std::env::var("OCAK_SPLIT_MODEL") else { return };
        let host: usize = std::env::var("OCAK_SPLIT_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let g = Arc::new(GgufFile::open(&path).unwrap());
        let cfg = ModelConfig::from_gguf(&g).unwrap();
        assert_eq!(one_card_only(&cfg), None);
        if is_qwen4(&cfg) {
            return; // see `split_matches_qwen4_bitwise`
        }
        let swa = crate::swa_pool::SwaPlan::for_model(&cfg, 4096, Some(2048));
        let (n, n_pages) = (cfg.n_layer, 256);
        let toks: Vec<u32> = (0..3000u32).map(|i| 1000 + (i * 7919) % 20000).collect();
        let pt: Vec<u32> = (0..n_pages as u32).rev().collect();
        // Everything a request does: a prompt, single steps, greedy steps, going back to a state, all rows.
        let run = |e: &mut dyn Executor| {
            let both = Out {
                logits: true,
                hidden: true,
            };
            let mut seen: Vec<Vec<f32>> = Vec::new();
            e.reset_recurrent().unwrap();
            e.forward_batch(&toks[..2100], 0, &pt, both).unwrap();
            seen.extend([e.logits().to_vec(), e.hidden().to_vec()]);
            let state = e.export_recurrent().unwrap().unwrap();
            for i in 2100..2104 {
                e.forward(toks[i], i, &pt, both).unwrap();
                seen.extend([e.logits().to_vec(), e.hidden().to_vec()]);
            }
            let greedy = e.forward_argmax(toks[2104], 2104, &pt).unwrap().unwrap();
            assert!(e.import_recurrent(&state).unwrap());
            e.forward_batch(&toks[2100..2110], 2100, &pt, both).unwrap();
            seen.extend([e.logits().to_vec(), vec![greedy as f32]]);
            seen.extend(e.forward_batch_collect_hiddens(&toks[2110..2400], 2110, &pt, both).unwrap());
            e.forward_batch_logits(&toks[2400..2440], 2400, &pt, &mut |_, l| seen.push(l.to_vec()))
                .unwrap();
            // Drafts: all rows, going back to the second token, and a step from there; with the taps of a drafter.
            let n_drafts = e.reserve_verify_state(3);
            assert!(n_drafts > 0);
            e.set_layer_taps(&[n - 1, 0, n / 2], 100);
            e.set_tap_steps(true);
            for (i, greedy) in [(2440, true), (2450, false)] {
                e.forward_batch(&toks[i - 9..i], i - 9, &pt, both).unwrap();
                let t = &toks[i..i + n_drafts + 1];
                if greedy {
                    let (best, hs) = e.forward_verify_argmax(t, i, &pt).unwrap().unwrap();
                    seen.push(best.iter().map(|&b| b as f32).collect());
                    seen.extend(hs);
                } else {
                    let (ls, hs) = e.forward_verify_logits(t, i, &pt).unwrap().unwrap();
                    seen.extend(ls.into_iter().chain(hs));
                }
                e.restore_recurrent_to(n_drafts - 1).unwrap();
                e.forward(toks[i + n_drafts], i + n_drafts, &pt, both).unwrap();
                seen.push(e.logits().to_vec());
                let taps = e.take_layer_taps();
                assert_eq!(taps.len(), (9 + n_drafts + 1 + 1) * 3 * cfg.n_embd);
                seen.push(taps);
            }
            e.set_layer_taps(&[], 0);
            e.set_tap_steps(false);
            // A card that fails ends the prompt for all of them.
            assert!(e.forward_batch(&toks[..2100], 0, &vec![0; 1 << 20], both).is_err());
            // Several chats, each with its own pages, ring and recurrent state: three at a time, then two.
            let hybrid = e.supports_hybrid_slots();
            let lens = [90, 41, 17];
            let pages = |id: usize| &pt[id * 8..(id + 1) * 8];
            for (id, len) in lens.into_iter().enumerate() {
                assert!(!hybrid || e.slot_state_alloc(id).unwrap());
                e.reset_recurrent().unwrap();
                e.set_swa_lease(id);
                e.forward_batch(&toks[id * 100..id * 100 + len], 0, pages(id), both).unwrap();
                if hybrid {
                    e.slot_state_save(id).unwrap();
                }
            }
            for i in 0..5 {
                let ids = if i < 3 { 0..3 } else { 1..3 };
                let steps: Vec<SlotStep<'_>> = ids
                    .map(|id| SlotStep {
                        token: toks[500 + id * 10 + i],
                        pos: lens[id] + i,
                        page_table: pages(id),
                        rec_slot: id,
                        rope_delta: 0,
                        swa_lease: id,
                    })
                    .collect();
                let rows = e.forward_multi_slot(&steps).unwrap().expect("several chats in one step");
                assert_eq!(rows.len(), steps.len());
                seen.extend(rows);
            }
            if hybrid {
                (0..lens.len()).for_each(|id| e.slot_state_free(id));
            }
            e.set_swa_lease(0);
            // A picture between two texts, then a lone row of one, and a sound.
            if cfg.rope_sections.is_some() || cfg.image_linear_positions() {
                let ne = cfg.n_embd;
                let noise: Vec<f32> = (0..260 * ne).map(|i| ((i * 7919) % 2003) as f32 / 2003.0 - 0.5).collect();
                let all: Vec<&[f32]> = noise.chunks_exact(ne).collect();
                e.reset_recurrent().unwrap();
                e.forward_batch(&toks[..20], 0, &pt, both).unwrap();
                for (at, n, audio) in [(20, 256, false), (276, 1, false), (277, 60, true)] {
                    let ds: Vec<Vec<&[f32]>> = (0..n).map(|i| (0..cfg.n_deepstack).map(|k| all[i + k + 1]).collect()).collect();
                    let rope: Vec<[i32; 3]> = (0..n as i32).map(|i| [20, 20 + i / 16, 20 + i % 16]).collect();
                    e.set_media_audio(audio);
                    e.forward_image_batch(&all[..n], &ds, at, &rope, &pt, both).unwrap();
                    e.set_media_audio(false);
                    seen.extend([e.logits().to_vec(), e.hidden().to_vec()]);
                }
                e.set_rope_delta(if cfg.rope_sections.is_some() { -240 } else { 0 }).unwrap();
                e.forward_batch(&toks[337..360], 337, &pt, both).unwrap();
                e.forward(toks[360], 360, &pt, both).unwrap();
                seen.extend([e.logits().to_vec(), e.hidden().to_vec()]);
                e.set_rope_delta(0).unwrap();
            }
            seen
        };
        let whole = {
            let mut e = VkExec::new(Arc::clone(&g), cfg.clone(), n_pages, host, swa.clone()).unwrap();
            run(&mut e)
        };
        for cuts in [vec![n / 2], vec![1], vec![n - 1], vec![n / 3, n * 2 / 3]] {
            let ends = cuts.iter().copied().chain([n]);
            let starts = [0].into_iter().chain(cuts.iter().copied());
            let parts = starts
                .zip(ends)
                .map(|(a, b)| {
                    let ctx = VkContext::new().unwrap();
                    VkExec::new_part(
                        Some(ctx),
                        Arc::clone(&g),
                        cfg.clone(),
                        n_pages,
                        (host * (b - a)).div_ceil(n),
                        swa.clone(),
                        a..b,
                    )
                    .unwrap()
                })
                .collect();
            let split = run(&mut SplitExec::of(parts));
            assert_eq!(split.len(), whole.len());
            let bad = split.iter().zip(&whole).filter(|(a, b)| a != b).count();
            let far = split
                .iter()
                .zip(&whole)
                .flat_map(|(a, b)| a.iter().zip(b))
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("{path}: cut at {cuts:?}: {bad} of {} rows differ, by up to {far}", whole.len());
            if host == 0 {
                assert_eq!(bad, 0);
            }
        }
    }

    /// The same for Qwen4: `OCAK_SPLIT_MODEL=qwen4.gguf OCAK_QWEN4_VRAM_EXPERTS_MB=2000 cargo test --release -p ocak-engine
    /// split_matches_qwen4 -- --ignored --nocapture`. Resident, cached and CPU experts round differently, so the limit has
    /// to keep the experts of all layers in host memory, for the parts too.
    #[test]
    #[ignore = "needs a Vulkan GPU and a Qwen4 GGUF"]
    fn split_matches_qwen4_bitwise() {
        let Ok(path) = std::env::var("OCAK_SPLIT_MODEL") else { return };
        let g = Arc::new(GgufFile::open(&path).unwrap());
        if !is_qwen4(&ModelConfig::from_gguf(&g).unwrap()) {
            return;
        }
        let n = crate::qwen4_exec::main_layers(&g).unwrap();
        let toks: Vec<u32> = (0..3000u32).map(|i| 1000 + (i * 7919) % 20000).collect();
        let run = |e: &mut dyn Executor| {
            let both = Out {
                logits: true,
                hidden: true,
            };
            let mut seen: Vec<Vec<f32>> = Vec::new();
            e.reset_recurrent().unwrap();
            e.forward_batch(&toks[..2100], 0, &[], both).unwrap();
            seen.extend([e.logits().to_vec(), e.hidden().to_vec(), e.mtp_hidden().to_vec()]);
            let state = e.export_linear_state().unwrap().unwrap();
            for i in 2100..2103 {
                e.forward(toks[i], i, &[], both).unwrap();
                seen.extend([e.logits().to_vec(), e.mtp_hidden().to_vec()]);
            }
            assert!(e.import_linear_state(&state).unwrap());
            seen.extend(e.forward_batch_collect_hiddens_tail(&toks[2100..2400], 2100, &[], 100).unwrap());
            let n_drafts = e.reserve_verify_state(3);
            assert!(n_drafts > 0);
            for (i, greedy) in [(2400, true), (2410, false)] {
                e.forward_batch(&toks[i..i + 5], i, &[], both).unwrap();
                let t = &toks[i + 5..i + 6 + n_drafts];
                if greedy {
                    let (best, hs) = e.forward_verify_argmax(t, i + 5, &[]).unwrap().unwrap();
                    seen.push(best.iter().map(|&b| b as f32).collect());
                    seen.extend(hs);
                } else {
                    let (ls, hs) = e.forward_verify_logits(t, i + 5, &[]).unwrap().unwrap();
                    seen.extend(ls.into_iter().chain(hs));
                }
                e.restore_recurrent_to(0).unwrap();
                e.forward_batch(&toks[i + 6..i + 10], i + 6, &[], both).unwrap();
                seen.push(e.logits().to_vec());
            }
            if e.native_mtp() {
                let h = e.mtp_hidden().to_vec();
                let first = e.mtp_draft(Some(&h), 1000, 2419).unwrap();
                seen.push(vec![first as f32, e.mtp_draft(None, first, 2420).unwrap() as f32]);
            }
            // Another chat takes the caches, the first one comes back.
            assert!(e.park_sequence(0, 2420).unwrap());
            let lens = [90, 41, 17];
            for (id, len) in lens.into_iter().enumerate() {
                assert!(e.slot_state_alloc(id).unwrap());
                e.reset_recurrent().unwrap();
                e.forward_batch(&toks[id * 100..id * 100 + len], 0, &[], both).unwrap();
                e.slot_state_save(id).unwrap();
            }
            for i in 0..5 {
                let ids = if i < 3 { 0..3 } else { 1..3 };
                let steps: Vec<SlotStep<'_>> = ids
                    .map(|id| SlotStep {
                        token: toks[500 + id * 10 + i],
                        pos: lens[id] + i,
                        page_table: &[],
                        rec_slot: id,
                        rope_delta: 0,
                        swa_lease: 0,
                    })
                    .collect();
                seen.extend(e.forward_multi_slot(&steps).unwrap().expect("several chats in one step"));
            }
            (0..lens.len()).for_each(|id| e.slot_state_free(id));
            assert!(e.unpark_sequence(0).unwrap());
            e.forward(toks[2420], 2420, &[], both).unwrap();
            seen.push(e.logits().to_vec());
            seen
        };
        let whole = run(&mut Qwen4VkExec::new(Arc::clone(&g), 8192).unwrap());
        for cuts in [vec![n / 2], vec![n / 3, n * 2 / 3]] {
            let ends = cuts.iter().copied().chain([n]);
            let starts = [0].into_iter().chain(cuts.iter().copied());
            let parts = starts
                .zip(ends)
                .map(|(a, b)| Qwen4VkExec::new_part(VkContext::new().unwrap(), Arc::clone(&g), 8192, Some(a..b)).unwrap())
                .collect();
            let split = run(&mut SplitExec::of(parts));
            assert_eq!(split.len(), whole.len());
            let bad: Vec<usize> = (0..whole.len()).filter(|&i| split[i] != whole[i]).collect();
            eprintln!("{path}: cut at {cuts:?}: {} of {} rows differ: {bad:?}", bad.len(), whole.len());
            assert!(bad.is_empty());
        }
    }
}
