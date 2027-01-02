use crate::encoder_vocab::{Unigram, UnigramParts, WordPiece};
use ocak_gguf::GgufFile;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, thiserror::Error)]
pub enum TokError {
    #[error("missing GGUF key: {0}")]
    Missing(String),
    #[error("unsupported tokenizer model: {0}")]
    Unsupported(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VocabKind {
    Spm,
    Bpe,
    /// Gemma 4: BPE merges over raw UTF-8 characters with `▁` for spaces; the text is only split at newline runs.
    Gemma4,
    /// BERT's WordPiece.
    WordPiece,
    /// SentencePiece's unigram model (XLM-RoBERTa, T5).
    Unigram,
}

pub struct Tokenizer {
    kind: VocabKind,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    tok_to_id: FxHashMap<String, u32>,
    /// BPE merges keyed by the token ids of the two halves (`left << 32 | right`): value is
    /// (rank, id of the merged token). Merges whose halves or result are not vocabulary tokens
    /// can never produce a token and are left out.
    merge_ranks: FxHashMap<u64, (u32, u32)>,
    /// Token id of each byte's GPT-2 character (`u32::MAX` when the vocabulary lacks it).
    byte_char_ids: [u32; 256],
    specials: Vec<(String, u32)>,
    /// Bytes that start some special token (a special can only begin at such a byte, which is
    /// always a UTF-8 char boundary).
    special_first: [bool; 256],
    /// The user-defined tokens among `specials` that are only white space (Gemma's runs of spaces and newlines), longest
    /// first. They carry no role, so they are matched in every text.
    blanks: Vec<(String, u32)>,
    byte_tokens: [Option<u32>; 256],
    bos: Option<u32>,
    eos: Option<u32>,
    eog: FxHashSet<u32>,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
    llama3_pre: bool,
    /// Case-splitting pre-tokenizer (`pre_tokenize_cased`) of Mistral's tekken and of GPT-4o, when the vocabulary
    /// uses one.
    cased: Option<Cased>,
    /// A pre-token that is a whole vocabulary token is that token, whatever the merges say (llama.cpp
    /// `ignore_merges`, set for the same `tokenizer.ggml.pre` values as there).
    ignore_merges: bool,
    /// SentencePiece `metaspace.prepend_scheme = first`: the space prefix goes only on the first piece of text, and
    /// not when that already starts with a space.
    spm_prepend_first: bool,
    /// MiniCPM5 splits digit groups off first and runs the word regex on what lies between, so whitespace right
    /// before a digit ends its piece and `\s+(?!\S)` keeps all of it.
    digits_first: bool,
    /// Pre-tokenizer letter class is `[\p{L}\p{M}]` (llama.cpp's `qwen35`), else `\p{L}`.
    marks_are_letters: bool,
    /// The pre-tokenizer of a vocabulary that has one of its own.
    own_pre: Option<fn(&str) -> Vec<(usize, usize)>>,
    /// Text is brought to Unicode's composed form (NFC) first.
    nfc: bool,
    chat_template: Option<String>,
    /// Tekken-family vocabulary (Mistral / NemoChonk): tool calls often carry code as a JSON string.
    tekken: bool,
    word_piece: Option<WordPiece>,
    unigram: Option<Unigram>,
    sep: Option<u32>,
    /// A pair of texts has a separator token between them, besides the end of the first (`tokenizer.ggml.add_sep_token`).
    add_sep: bool,
    /// Decoded bytes of every token, built on first use (JSON-mode masking reads all of them per
    /// generated token).
    bytes_table: std::sync::OnceLock<(Vec<u8>, Vec<u32>)>,
    sorted_vocab: std::sync::OnceLock<Vec<(u32, u32)>>,
}

#[inline]
fn merge_key(left: u32, right: u32) -> u64 {
    (left as u64) << 32 | right as u64
}

fn gpt2_byte_to_char_cached() -> &'static [char; 256] {
    static MAP: std::sync::OnceLock<[char; 256]> = std::sync::OnceLock::new();
    MAP.get_or_init(gpt2_byte_to_char)
}

fn gpt2_byte_to_char() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        let printable = (b >= b'!' as u32 && b <= b'~' as u32) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        let cp = if printable {
            b
        } else {
            let v = next;
            next += 1;
            v
        };
        map[b as usize] = char::from_u32(cp).unwrap();
    }
    map
}

/// Cached reverse of `gpt2_byte_to_char` as a flat 324-entry LUT (all GPT-2 mapped codepoints are <= 0x143).
fn gpt2_char_to_byte_lut() -> &'static [u16; 324] {
    static LUT: std::sync::OnceLock<[u16; 324]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [u16::MAX; 324];
        for (b, &c) in gpt2_byte_to_char_cached().iter().enumerate() {
            let cp = c as usize;
            if cp < t.len() {
                t[cp] = b as u16;
            }
        }
        t
    })
}

/// Opens a literal span in text passed to `Tokenizer::encode` (Unicode private use).
pub const LITERAL_OPEN: char = '\u{E000}';
/// Closes a literal span.
pub const LITERAL_CLOSE: char = '\u{E001}';
/// Stands before the opening and the closing tag of a tool call that the model wrote as one token (`IncrementalDetokenizer::marking`).
pub const CALL_MARK: char = '\u{E018}';

/// Removes literal-span fences, returning the clean text and the byte ranges (in the clean text)
/// that were fenced. Text without fences is borrowed unchanged.
fn strip_literal_fences(text: &str) -> (std::borrow::Cow<'_, str>, Vec<std::ops::Range<usize>>) {
    if !text.contains(LITERAL_OPEN) {
        return (std::borrow::Cow::Borrowed(text), Vec::new());
    }
    let mut clean = String::with_capacity(text.len());
    let mut ranges = Vec::new();
    let mut open: Option<usize> = None;
    for ch in text.chars() {
        match ch {
            LITERAL_OPEN if open.is_none() => open = Some(clean.len()),
            LITERAL_CLOSE if open.is_some() => {
                let start = open.take().unwrap();
                if start < clean.len() {
                    ranges.push(start..clean.len());
                }
            }
            LITERAL_OPEN | LITERAL_CLOSE => {}
            c => clean.push(c),
        }
    }
    if let Some(start) = open {
        if start < clean.len() {
            ranges.push(start..clean.len());
        }
    }
    (std::borrow::Cow::Owned(clean), ranges)
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, TokError> {
        let model = g.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model {
            "llama" | "spm" => VocabKind::Spm,
            "gpt2" | "bpe" => VocabKind::Bpe,
            "gemma4" => VocabKind::Gemma4,
            "bert" => VocabKind::WordPiece,
            "t5" => VocabKind::Unigram,
            other => return Err(TokError::Unsupported(other.to_string())),
        };
        let tokens = g
            .strings("tokenizer.ggml.tokens")
            .ok_or_else(|| TokError::Missing("tokenizer.ggml.tokens".into()))?
            .clone();
        let n = tokens.len();
        let scores: Vec<f32> = g
            .floats("tokenizer.ggml.scores")
            .map(|v| v.iter().map(|&x| x as f32).collect())
            .unwrap_or_else(|| vec![0.0; n]);
        let token_types: Vec<i32> = g
            .ints("tokenizer.ggml.token_type")
            .map(|v| v.iter().map(|&x| x as i32).collect())
            .unwrap_or_else(|| vec![1; n]);

        let mut tok_to_id = FxHashMap::default();
        let mut specials = Vec::new();
        let mut blanks = Vec::new();
        let mut byte_tokens = [None; 256];
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            tok_to_id.entry(tok.clone()).or_insert(id);
            let tt = token_types.get(i).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                specials.push((tok.clone(), id));
                if tt == 4 && tok.chars().all(char::is_whitespace) {
                    blanks.push((tok.clone(), id));
                }
            }
            if tt == 6 && tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    byte_tokens[b as usize] = Some(id);
                }
            }
        }
        // Longest-first for greedy special-token matching
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        blanks.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let mut special_first = [false; 256];
        for (sp, _) in &specials {
            special_first[sp.as_bytes()[0] as usize] = true;
        }

        let mut merge_ranks: FxHashMap<u64, (u32, u32)> = FxHashMap::default();
        if let Some(ms) = g.strings("tokenizer.ggml.merges") {
            merge_ranks.reserve(ms.len());
            let mut cat = String::new();
            for (rank, m) in ms.iter().enumerate() {
                let Some((a, b)) = m.split_once(' ') else { continue };
                let (Some(&ia), Some(&ib)) = (tok_to_id.get(a), tok_to_id.get(b)) else {
                    continue;
                };
                cat.clear();
                cat.push_str(a);
                cat.push_str(b);
                if let Some(&im) = tok_to_id.get(cat.as_str()) {
                    merge_ranks.insert(merge_key(ia, ib), (rank as u32, im));
                }
            }
        }
        let mut byte_char_ids = [u32::MAX; 256];
        let b2c = gpt2_byte_to_char_cached();
        let mut chbuf = [0u8; 4];
        for (b, slot) in byte_char_ids.iter_mut().enumerate() {
            if let Some(&id) = tok_to_id.get(&*b2c[b].encode_utf8(&mut chbuf)) {
                *slot = id;
            }
        }

        // An id outside the vocabulary (some conversions leave one behind) means no BOS.
        let bos = g.get_u64("tokenizer.ggml.bos_token_id").filter(|&v| v < n as u64).map(|v| v as u32);
        let eos = g.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32);
        let id_or = |key: &str, default: u32| {
            let id = g.get_u64(key).filter(|&v| v < n as u64).map(|v| v as u32);
            id.or(Some(default).filter(|&d| (d as usize) < n))
        };
        let (bos, eos) = match kind {
            VocabKind::WordPiece => (id_or("tokenizer.ggml.bos_token_id", 101), eos),
            VocabKind::Unigram => (bos, id_or("tokenizer.ggml.eos_token_id", 1)),
            _ => (bos, eos),
        };
        let mut eog = FxHashSet::default();
        if let Some(id) = eos {
            eog.insert(id);
        }
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(id) = g.get_u64(key) {
                eog.insert(id as u32);
            }
        }
        let is_harmony = tok_to_id.contains_key("<|return|>") && tok_to_id.contains_key("<|channel|>");
        for txt in [
            "</s>",
            "<|im_end|>",
            "<|end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            // Gemma 1 to 3: some files (ggml-org's Gemma 3) only name `<eos>` as the end.
            "<end_of_turn>",
            "<turn|>",
            "<|tool_response>",
            // Gemma 4 files that name `<turn|>` as the end: the model writes this one after a tool call.
            "<eos>",
            // MiniCPM-o: the end of a spoken reply.
            "<|tts_eos|>",
        ] {
            // In OpenAI Harmony (gpt-oss), `<|end|>` closes a channel (e.g. `analysis` before `final`),
            // NOT end-of-generation; `<|return|>` and `<|call|>` are the EOG tokens.
            if is_harmony && txt == "<|end|>" {
                continue;
            }
            if let Some(&id) = tok_to_id.get(txt) {
                eog.insert(id);
            }
        }
        if is_harmony {
            for txt in ["<|return|>", "<|call|>"] {
                if let Some(&id) = tok_to_id.get(txt) {
                    eog.insert(id);
                }
            }
        }

        let pre = g.get_str("tokenizer.ggml.pre").unwrap_or("");
        if pre == "flint" {
            // Flint ends its turn by opening the next one.
            eog.extend(["<|user|>", "<|observation|>"].iter().filter_map(|t| tok_to_id.get(*t)));
        }
        if pre == "gigachat4" {
            eog.extend(tok_to_id.get("<|message_sep|>"));
        }
        // llama.cpp defaults BOS on for SPM and for these llama3-style BPE vocabs when the GGUF has no
        // explicit `add_bos_token` (Llama 3.x files usually omit it; its chat layout relies on it).
        let bos_by_default = matches!(kind, VocabKind::Spm | VocabKind::WordPiece)
            || matches!(
                pre,
                "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0" | "lfm2"
            );
        let add_bos = g.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(bos_by_default);
        let add_space_prefix = g
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(matches!(kind, VocabKind::Spm | VocabKind::Unigram));
        let llama3_pre = pre.contains("llama3")
            || pre == "llama-v3"
            || pre.contains("llama-bpe")
            || pre == "dbrx"
            || pre == "smaug-bpe"
            || pre == "glm4"
            || pre == "chatglm-bpe"
            || pre.contains("minicpm")
            || pre.contains("inkling")
            || pre.contains("lfm");
        let cased = match pre {
            "tekken" | "pixtral" => Some(Cased {
                digits: Digits::One,
                contractions: false,
                real_case: false,
            }),
            "tekken-num3" => Some(Cased {
                digits: Digits::Right3,
                contractions: false,
                real_case: false,
            }),
            "inkling2" | "gpt-4o" | "llama4" | "kanana2" | "talkie" | "gigachat4" => Some(Cased {
                digits: Digits::Left3,
                contractions: true,
                real_case: pre == "gigachat4",
            }),
            _ => None,
        };
        let ignore_merges = matches!(
            pre,
            "minicpm5"
                | "llama3"
                | "llama-v3"
                | "llama-bpe"
                | "falcon3"
                | "falcon-h1"
                | "midm-2.0"
                | "jina-v5-nano"
                | "lfm2"
                | "youtu"
                | "qwen4"
                | "glm4"
                | "glm5"
                | "tekken"
                | "pixtral"
                | "tekken-num3"
                | "inkling2"
        );
        let spm_prepend_first = g.get_str("tokenizer.ggml.metaspace.prepend_scheme") == Some("first");
        let digits_first = pre == "minicpm5";
        let marks_are_letters = pre == "qwen35" || pre == "qwen4";
        let chat_template = g.get_str("tokenizer.chat_template").map(|s| s.to_string());

        let word_piece = (kind == VocabKind::WordPiece).then(|| {
            let lowercase = g.get_bool("tokenizer.ggml.normalizer.lowercase").unwrap_or(true);
            WordPiece {
                lowercase,
                strip_accents: g.get_bool("tokenizer.ggml.normalizer.strip_accents").unwrap_or(lowercase),
                unknown: id_or("tokenizer.ggml.unknown_token_id", 100).unwrap_or(0),
                longest: tokens.iter().map(String::len).max().unwrap_or(0),
            }
        });
        let unigram = (kind == VocabKind::Unigram).then(|| {
            let map = g.ints("tokenizer.ggml.precompiled_charsmap");
            Unigram::new(UnigramParts {
                tokens: &tokens,
                scores: &scores,
                types: &token_types,
                byte_tokens: &byte_tokens,
                unknown: id_or("tokenizer.ggml.unknown_token_id", 2).unwrap_or(0),
                map: map.map(|m| m.iter().map(|v| *v as u8).collect()).unwrap_or_default(),
                space_prefix: add_space_prefix,
                merge_spaces: g.get_bool("tokenizer.ggml.remove_extra_whitespaces").unwrap_or(false),
            })
        });

        Ok(Self {
            kind,
            tokens,
            scores,
            token_types,
            tok_to_id,
            merge_ranks,
            byte_char_ids,
            specials,
            special_first,
            blanks,
            byte_tokens,
            bos,
            eos,
            eog,
            add_bos,
            add_eos: g.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(kind == VocabKind::Unigram),
            add_space_prefix,
            llama3_pre,
            cased,
            ignore_merges,
            spm_prepend_first,
            digits_first,
            marks_are_letters,
            own_pre: match pre {
                "spark2_5" => Some(pre_tokenize_spark),
                "deepseek-v3" | "hunyuan-dense" => Some(pre_tokenize_deepseek3),
                "flint" => Some(pre_tokenize_flint),
                "gpt-2" | "gpt2" | "mellum" | "roberta-bpe" | "granite-docling" => Some(pre_tokenize_gpt2),
                "refact" | "smollm" | "mellum2" => Some(pre_tokenize_refact),
                "raon" => Some(pre_tokenize_raon),
                _ => None,
            },
            nfc: pre == "raon",
            chat_template,
            tekken: matches!(pre, "tekken" | "pixtral" | "tekken-num3"),
            word_piece,
            unigram,
            sep: match kind {
                VocabKind::WordPiece => id_or("tokenizer.ggml.seperator_token_id", 102),
                _ => id_or("tokenizer.ggml.seperator_token_id", u32::MAX),
            },
            // XLM-RoBERTa and RoBERTa are trained with two marks between the texts; some files do not say so.
            add_sep: g
                .get_bool("tokenizer.ggml.add_sep_token")
                .unwrap_or(kind != VocabKind::Bpe || pre == "roberta-bpe"),
            bytes_table: std::sync::OnceLock::new(),
            sorted_vocab: Default::default(),
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }
    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.contains(&id)
    }
    /// Ordinary vocabulary tokens (normal or byte); everything else separates text.
    pub fn is_plain(&self, id: u32) -> bool {
        matches!(self.token_types.get(id as usize).copied(), Some(1 | 6))
    }
    /// Mistral's tekken tokenizer family (including pixtral / tekken-num3).
    pub fn is_tekken(&self) -> bool {
        self.tekken
    }
    /// All end-of-generation token ids.
    pub fn eog_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.eog.iter().copied()
    }
    pub fn add_bos(&self) -> bool {
        self.add_bos
    }
    /// Texts for an embedding model end with the EOS token (`tokenizer.ggml.add_eos_token`). `encode` never adds it.
    pub fn add_eos(&self) -> bool {
        self.add_eos
    }
    /// The first `max` of ready tokens. An end mark (EOS or SEP) stays the last one.
    pub fn cut_tokens(&self, tokens: &[u32], max: usize) -> Vec<u32> {
        if tokens.len() <= max {
            return tokens.to_vec();
        }
        let end = tokens.last().copied().filter(|&t| self.eos == Some(t) || self.sep == Some(t));
        let kept = &tokens[..max - usize::from(end.is_some())];
        kept.iter().copied().chain(end).collect()
    }
    /// The tokens a text encoder reads for one text, or for a pair (a query and a document), and where the second
    /// text starts. At most `max`: the end of the longer text is dropped.
    pub fn encode_for_encoder(&self, a: &str, b: Option<&str>, max: usize) -> (Vec<u32>, usize) {
        let mut a = self.encode(a, false, false);
        let mut b = b.map(|b| self.encode(b, false, false));
        let bos = self.bos.filter(|_| self.add_bos);
        let word_piece = self.kind == VocabKind::WordPiece;
        let end = if word_piece { self.sep } else { self.eos.filter(|_| self.add_eos) };
        let sep = self.sep.filter(|_| self.add_sep && !word_piece);
        let marks = usize::from(bos.is_some())
            + usize::from(end.is_some()) * (1 + usize::from(b.is_some()))
            + usize::from(sep.is_some() && b.is_some());
        let room = max.saturating_sub(marks);
        let other = b.as_ref().map_or(0, Vec::len);
        if a.len() + other > room {
            // The document gives way first, but a query keeps at most half of the room.
            let query = a.len().min(if b.is_some() {
                (room / 2).max(room.saturating_sub(other))
            } else {
                room
            });
            a.truncate(query);
            if let Some(b) = &mut b {
                b.truncate(room - query);
            }
        }
        let mut out: Vec<u32> = bos.into_iter().chain(a).chain(end).collect();
        let Some(b) = b else {
            let n = out.len();
            return (out, n);
        };
        out.extend(sep);
        let second = out.len();
        out.extend(b.into_iter().chain(end));
        (out, second)
    }
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }
    /// Texts of the control tokens, the longest first.
    pub fn control_texts(&self) -> Vec<String> {
        let controls = self
            .tokens
            .iter()
            .zip(&self.token_types)
            .filter(|(t, ty)| **ty == 3 && t.chars().nth(1).is_some());
        let mut out: Vec<String> = controls.map(|(t, _)| t.clone()).collect();
        out.sort_by_key(|t| std::cmp::Reverse(t.len()));
        out
    }
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }
    /// Whether `encode` recognises the token's text as a whole (control and user-defined tokens).
    pub fn is_special(&self, id: u32) -> bool {
        matches!(self.token_types.get(id as usize), Some(3 | 4))
    }
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.tok_to_id.get(text).copied()
    }

    /// True when every token id of `draft` means the same here (same text and type, same BOS / EOS) and
    /// this vocabulary is at least as large, so a draft model's token ids are valid for this model
    /// (draft-model speculation; e.g. Gemma 3 1B drafting for 27B, whose vocabulary adds image ids).
    pub fn accepts_draft_vocab(&self, draft: &Tokenizer) -> bool {
        let n = draft.tokens.len();
        self.tokens.len() >= n
            && self.tokens[..n] == draft.tokens[..]
            && self.token_types.get(..n) == draft.token_types.get(..n)
            && self.bos == draft.bos
            && self.eos == draft.eos
    }

    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        if text.is_empty() {
            return out;
        }
        // Literal spans (chat message content fenced by the template): special tokens are not
        // recognised inside them, so user text cannot inject role / turn / sequence tokens. The
        // fence characters are removed; fragment boundaries stay where they were, so prompts
        // without special-token text inside content tokenize exactly as before.
        let (clean, literal) = strip_literal_fences(text);
        let text: &str = &clean;
        if (!parse_special && self.blanks.is_empty()) || self.specials.is_empty() {
            self.encode_fragment(text, true, &mut out);
            return out;
        }
        let mut lit = literal.iter().peekable();
        // Split on control / user_defined tokens longest-first
        let mut pos = 0;
        let mut seg_start = 0;
        let mut first_fragment = true;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            while lit.peek().is_some_and(|r| r.end <= pos) {
                lit.next();
            }
            let in_literal = !parse_special || lit.peek().is_some_and(|r| r.start <= pos);
            if self.special_first[rest.as_bytes()[0] as usize] {
                for (sp, id) in if in_literal { &self.blanks } else { &self.specials } {
                    if rest.starts_with(sp.as_str()) {
                        matched = Some((sp.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if pos > seg_start {
                    self.encode_fragment(&text[seg_start..pos], first_fragment, &mut out);
                }
                out.push(id);
                pos += len;
                seg_start = pos;
                first_fragment = false;
            } else {
                // Skip to the next byte that can start a special token.
                let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
                pos += text.as_bytes()[pos..]
                    .iter()
                    .position(|&b| self.special_first[b as usize])
                    .unwrap_or(text.len() - pos);
            }
        }
        if seg_start < text.len() {
            self.encode_fragment(&text[seg_start..], first_fragment, &mut out);
        }
        out
    }

    fn encode_fragment(&self, text: &str, is_first: bool, out: &mut Vec<u32>) {
        match self.kind {
            VocabKind::Spm => self.encode_spm(text, is_first, out),
            VocabKind::Bpe => self.encode_bpe(text, out),
            VocabKind::Gemma4 => self.encode_gemma4(text, out),
            VocabKind::WordPiece => {
                if let Some(w) = &self.word_piece {
                    w.encode(text, &self.tok_to_id, out);
                }
            }
            VocabKind::Unigram => {
                if let Some(u) = &self.unigram {
                    u.encode(text, out);
                }
            }
        }
    }

    fn encode_spm(&self, text: &str, is_first: bool, out: &mut Vec<u32>) {
        let mut norm = String::with_capacity(text.len() + 3);
        if is_first && self.add_space_prefix && !(self.spm_prepend_first && text.starts_with(' ')) {
            norm.push('\u{2581}');
        }
        for c in text.chars() {
            if c == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(c);
            }
        }
        #[derive(Clone, Copy)]
        struct SpmCand {
            score: f32,
            left: u32,
            right: u32,
            gen_l: u32,
            gen_r: u32,
            id: u32,
        }
        impl PartialEq for SpmCand {
            fn eq(&self, other: &Self) -> bool {
                self.score.to_bits() == other.score.to_bits() && self.left == other.left
            }
        }
        impl Eq for SpmCand {}
        impl PartialOrd for SpmCand {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for SpmCand {
            fn cmp(&self, other: &Self) -> Ordering {
                self.score.total_cmp(&other.score).then_with(|| other.left.cmp(&self.left))
            }
        }
        struct Node {
            start: u32,
            end: u32,
            prev: u32,
            next: u32,
            gen: u32,
            id: u32,
            alive: bool,
        }
        const NONE: u32 = u32::MAX;
        let mut nodes: Vec<Node> = norm
            .char_indices()
            .enumerate()
            .map(|(i, (s, c))| Node {
                start: s as u32,
                end: (s + c.len_utf8()) as u32,
                prev: if i == 0 { NONE } else { (i - 1) as u32 },
                next: (i + 1) as u32,
                gen: 0,
                id: NONE,
                alive: true,
            })
            .collect();
        if let Some(last) = nodes.last_mut() {
            last.next = NONE;
        }
        if nodes.len() >= 2 {
            let mut heap: BinaryHeap<SpmCand> = BinaryHeap::with_capacity(nodes.len());
            let try_push = |l: u32, r: u32, nodes: &[Node], heap: &mut BinaryHeap<SpmCand>| {
                if l == NONE || r == NONE {
                    return;
                }
                let (nl, nr) = (&nodes[l as usize], &nodes[r as usize]);
                if !nl.alive || !nr.alive {
                    return;
                }
                let merged = &norm[nl.start as usize..nr.end as usize];
                if let Some(&id) = self.tok_to_id.get(merged) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    heap.push(SpmCand {
                        score,
                        left: l,
                        right: r,
                        gen_l: nl.gen,
                        gen_r: nr.gen,
                        id,
                    });
                }
            };
            for i in 0..nodes.len() - 1 {
                try_push(i as u32, (i + 1) as u32, &nodes, &mut heap);
            }
            while let Some(c) = heap.pop() {
                let (l, r) = (c.left as usize, c.right as usize);
                if !nodes[l].alive || !nodes[r].alive || nodes[l].next != c.right || nodes[l].gen != c.gen_l || nodes[r].gen != c.gen_r {
                    continue;
                }
                nodes[l].end = nodes[r].end;
                nodes[l].gen += 1;
                nodes[l].id = c.id;
                nodes[r].alive = false;
                let rn = nodes[r].next;
                nodes[l].next = rn;
                if rn != NONE {
                    nodes[rn as usize].prev = c.left;
                }
                try_push(nodes[l].prev, c.left, &nodes, &mut heap);
                try_push(c.left, rn, &nodes, &mut heap);
            }
        }
        let mut cur = if nodes.is_empty() { NONE } else { 0 };
        while cur != NONE {
            let n = &nodes[cur as usize];
            if n.id != NONE {
                out.push(n.id);
            } else {
                let p = &norm[n.start as usize..n.end as usize];
                if let Some(&id) = self.tok_to_id.get(p) {
                    out.push(id);
                } else {
                    for b in p.as_bytes() {
                        if let Some(id) = self.byte_tokens[*b as usize] {
                            out.push(id);
                        }
                    }
                }
            }
            cur = n.next;
        }
    }

    /// Gemma 4 tokenizer (llama.cpp `gemma4` pre-tokenizer): split into runs of non-newlines and runs of newlines,
    /// map spaces to `▁`, then BPE-merge UTF-8 characters. A newline-only run that is itself a token stays whole.
    fn encode_gemma4(&self, text: &str, out: &mut Vec<u32>) {
        struct Node {
            start: u32,
            end: u32,
            prev: u32,
            next: u32,
            gen: u32,
            /// Token id of this symbol (`u32::MAX`: not a vocabulary token, so it never merges).
            id: u32,
            alive: bool,
        }
        const NONE: u32 = u32::MAX;
        // (rank, left, right, left gen, right gen, merged token id)
        type Cand = Reverse<(u32, u32, u32, u32, u32, u32)>;
        let mut mapped = String::new();
        let mut nodes: Vec<Node> = Vec::new();
        let mut heap: BinaryHeap<Cand> = BinaryHeap::new();
        let has_merges = !self.merge_ranks.is_empty();

        let mut start = 0usize;
        let bytes_all = text.as_bytes();
        while start < bytes_all.len() {
            let is_nl = bytes_all[start] == b'\n';
            let mut end = start + 1;
            while end < bytes_all.len() && (bytes_all[end] == b'\n') == is_nl {
                end += 1;
            }
            let word = &text[start..end];
            start = end;

            if is_nl {
                if let Some(&id) = self.tok_to_id.get(word) {
                    out.push(id);
                    continue;
                }
            }
            mapped.clear();
            nodes.clear();
            for ch in word.chars() {
                let c = if ch == ' ' { '\u{2581}' } else { ch };
                let a = mapped.len();
                mapped.push(c);
                let b = mapped.len();
                let id = self.tok_to_id.get(&mapped[a..b]).copied().unwrap_or(u32::MAX);
                let iu = nodes.len() as u32;
                nodes.push(Node {
                    start: a as u32,
                    end: b as u32,
                    prev: if iu == 0 { NONE } else { iu - 1 },
                    next: iu + 1,
                    gen: 0,
                    id,
                    alive: true,
                });
            }
            if let Some(last) = nodes.last_mut() {
                last.next = NONE;
            }
            if has_merges && nodes.len() >= 2 {
                heap.clear();
                let try_push = |l: u32, r: u32, nodes: &[Node], heap: &mut BinaryHeap<Cand>| {
                    if l == NONE || r == NONE {
                        return;
                    }
                    let nl = &nodes[l as usize];
                    let nr = &nodes[r as usize];
                    if !nl.alive || !nr.alive || nl.id == u32::MAX || nr.id == u32::MAX {
                        return;
                    }
                    if let Some(&(rank, merged)) = self.merge_ranks.get(&merge_key(nl.id, nr.id)) {
                        heap.push(Reverse((rank, l, r, nl.gen, nr.gen, merged)));
                    }
                };
                for i in 0..(nodes.len() - 1) as u32 {
                    try_push(i, i + 1, &nodes, &mut heap);
                }
                while let Some(Reverse((_, l, r, gl, gr, merged))) = heap.pop() {
                    let (lu, ru) = (l as usize, r as usize);
                    if !nodes[lu].alive || !nodes[ru].alive || nodes[lu].next != r || nodes[lu].gen != gl || nodes[ru].gen != gr {
                        continue;
                    }
                    nodes[lu].end = nodes[ru].end;
                    nodes[lu].id = merged;
                    nodes[lu].gen += 1;
                    nodes[ru].alive = false;
                    let rn = nodes[ru].next;
                    nodes[lu].next = rn;
                    if rn != NONE {
                        nodes[rn as usize].prev = l;
                    }
                    try_push(nodes[lu].prev, l, &nodes, &mut heap);
                    try_push(l, rn, &nodes, &mut heap);
                }
            }
            let mut cur = if nodes.is_empty() { NONE } else { 0 };
            while cur != NONE {
                let n = &nodes[cur as usize];
                if n.id != u32::MAX {
                    out.push(n.id);
                } else {
                    // Unmerged unknown character: emit its UTF-8 bytes as `<0xXX>` tokens.
                    for &byte in &mapped.as_bytes()[n.start as usize..n.end as usize] {
                        if let Some(id) = self.byte_tokens[byte as usize] {
                            out.push(id);
                        }
                    }
                }
                cur = n.next;
            }
        }
    }

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        struct Node {
            prev: u32,
            next: u32,
            gen: u32,
            /// Token id of this symbol (`u32::MAX`: not a vocabulary token, so it never merges).
            id: u32,
            alive: bool,
        }
        const NONE: u32 = u32::MAX;
        // (rank, left, right, left gen, right gen, merged token id)
        type Cand = Reverse<(u32, u32, u32, u32, u32, u32)>;
        let has_merges = !self.merge_ranks.is_empty();
        let mut nodes: Vec<Node> = Vec::new();
        let mut heap: BinaryHeap<Cand> = BinaryHeap::new();
        let composed: String;
        let text = if self.nfc && !unicode_normalization::is_nfc(text) {
            composed = text.nfc().collect();
            &composed
        } else {
            text
        };
        let pre = if let Some(c) = self.cased {
            pre_tokenize_cased(text, c)
        } else if let Some(split) = self.own_pre {
            split(text)
        } else {
            pre_tokenize_bpe(text, self.llama3_pre, self.marks_are_letters, self.digits_first)
        };
        let mut mapped = String::new();
        for (s, e) in pre {
            let bytes = &text.as_bytes()[s..e];
            if self.ignore_merges && bytes.len() >= 2 {
                mapped.clear();
                let b2c = gpt2_byte_to_char_cached();
                mapped.extend(bytes.iter().map(|&b| b2c[b as usize]));
                if let Some(&id) = self.tok_to_id.get(mapped.as_str()) {
                    out.push(id);
                    continue;
                }
            }
            // Fast paths for 1- and 2-byte pre-tokens (punctuation, spaces, digits, short words):
            // avoid building the linked node list and min-heap entirely.
            if bytes.len() == 1 {
                let id = self.byte_char_ids[bytes[0] as usize];
                if id != u32::MAX {
                    out.push(id);
                    continue;
                }
            } else if bytes.len() == 2 {
                let id0 = self.byte_char_ids[bytes[0] as usize];
                let id1 = self.byte_char_ids[bytes[1] as usize];
                if id0 != u32::MAX && id1 != u32::MAX {
                    if has_merges {
                        if let Some(&(_, merged)) = self.merge_ranks.get(&merge_key(id0, id1)) {
                            out.push(merged);
                            continue;
                        }
                    }
                    out.push(id0);
                    out.push(id1);
                    continue;
                }
            }
            nodes.clear();
            nodes.reserve(bytes.len());
            for (i, &b) in bytes.iter().enumerate() {
                let iu = i as u32;
                nodes.push(Node {
                    prev: if i == 0 { NONE } else { iu - 1 },
                    next: iu + 1,
                    gen: 0,
                    id: self.byte_char_ids[b as usize],
                    alive: true,
                });
            }
            if let Some(last) = nodes.last_mut() {
                last.next = NONE;
            }
            if has_merges && nodes.len() >= 2 {
                // O(n log n) min-heap BPE merge with exact leftmost tie-breaking, on token ids: no string
                // hashing in the loop, and the merged token id comes with the rank.
                heap.clear();
                let try_push = |l: u32, r: u32, nodes: &[Node], heap: &mut BinaryHeap<Cand>| {
                    if l == NONE || r == NONE {
                        return;
                    }
                    let nl = &nodes[l as usize];
                    let nr = &nodes[r as usize];
                    if !nl.alive || !nr.alive || nl.id == u32::MAX || nr.id == u32::MAX {
                        return;
                    }
                    if let Some(&(rank, merged)) = self.merge_ranks.get(&merge_key(nl.id, nr.id)) {
                        heap.push(Reverse((rank, l, r, nl.gen, nr.gen, merged)));
                    }
                };
                for i in 0..(nodes.len() - 1) as u32 {
                    try_push(i, i + 1, &nodes, &mut heap);
                }
                while let Some(Reverse((_, l, r, gl, gr, merged))) = heap.pop() {
                    let (lu, ru) = (l as usize, r as usize);
                    if !nodes[lu].alive || !nodes[ru].alive || nodes[lu].next != r || nodes[lu].gen != gl || nodes[ru].gen != gr {
                        continue;
                    }
                    nodes[lu].gen += 1;
                    nodes[lu].id = merged;
                    nodes[ru].alive = false;
                    let rn = nodes[ru].next;
                    nodes[lu].next = rn;
                    if rn != NONE {
                        nodes[rn as usize].prev = l;
                    }
                    try_push(nodes[lu].prev, l, &nodes, &mut heap);
                    try_push(l, rn, &nodes, &mut heap);
                }
            }
            let mut cur = if nodes.is_empty() { NONE } else { 0 };
            while cur != NONE {
                let n = &nodes[cur as usize];
                if n.id != u32::MAX {
                    out.push(n.id);
                } else {
                    // Unmerged single-byte node whose character is not in byte_char_ids: look up directly.
                    let ch = gpt2_byte_to_char_cached()[bytes[cur as usize] as usize];
                    let mut buf = [0u8; 4];
                    let s1 = ch.encode_utf8(&mut buf);
                    if let Some(&id) = self.tok_to_id.get(&*s1) {
                        out.push(id);
                    }
                }
                cur = n.next;
            }
        }
    }

    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.token_bytes_ref(id).to_vec()
    }

    /// The tokens that have bytes, sorted by them, each with the number of leading bytes that it shares with the one before.
    pub(crate) fn sorted_vocab(&self) -> &[(u32, u32)] {
        self.sorted_vocab.get_or_init(|| {
            let (data, offs) = self.token_bytes_table();
            let bytes = |id: u32| &data[offs[id as usize] as usize..offs[id as usize + 1] as usize];
            let mut ids: Vec<u32> = (0..offs.len().saturating_sub(1) as u32).filter(|&i| !bytes(i).is_empty()).collect();
            ids.sort_unstable_by(|&a, &b| bytes(a).cmp(bytes(b)));
            let mut before: &[u8] = &[];
            let with_shared = ids.into_iter().map(|id| {
                let b = bytes(id);
                let shared = b.iter().zip(before).take_while(|(x, y)| x == y).count();
                before = b;
                (id, shared as u32)
            });
            with_shared.collect()
        })
    }

    /// Decoded bytes of all tokens: (data, offsets); token i is data[offs[i]..offs[i + 1]].
    pub fn token_bytes_table(&self) -> (&[u8], &[u32]) {
        let _ = self.token_bytes_ref(0);
        let (d, o) = self.bytes_table.get().expect("built above");
        (d, o)
    }

    /// Borrowed decoded bytes of a token (from a table built once per tokenizer).
    pub fn token_bytes_ref(&self, id: u32) -> &[u8] {
        // One contiguous byte array + offsets (a scan over the vocabulary stays sequential).
        let (data, offs) = self.bytes_table.get_or_init(|| {
            let mut data = Vec::with_capacity(self.tokens.len() * 6);
            let mut offs = Vec::with_capacity(self.tokens.len() + 1);
            offs.push(0u32);
            for i in 0..self.tokens.len() as u32 {
                self.append_token_bytes(i, &mut data);
                offs.push(u32::try_from(data.len()).unwrap_or(u32::MAX));
            }
            (data, offs)
        });
        let i = id as usize;
        if i + 1 >= offs.len() {
            return &[];
        }
        &data[offs[i] as usize..offs[i + 1] as usize]
    }

    fn append_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.tokens.get(id as usize) else {
            return;
        };
        let tt = self.token_types.get(id as usize).copied().unwrap_or(1);
        if tt == 3 {
            // Preserve reasoning-mode and tool-call control markers so reasoning and calls can be separated from answer text
            if matches!(
                tok.as_str(),
                "<think>"
                    | "</think>"
                    | "[THINK]"
                    | "[/THINK]"
                    | "<|content_thinking|>"
                    | "<|content_text|>"
                    | "<tool_call>"
                    | "</tool_call>"
                    | "<|tool_call_start|>"
                    | "<|tool_call_end|>"
                    | "<function"
                    | "</function>"
                    | "<param"
                    | "</param>"
                    | "<|message_model|>"
                    | "<|end_message|>"
                    | "<|content_invoke_tool_json|>"
                    | "<|start|>"
                    | "<|message|>"
                    | "<|eom|>"
                    | "<|channel|>"
                    | "<|constrain|>"
                    | "<|end|>"
                    | "<|call|>"
            ) {
                out.extend_from_slice(tok.as_bytes());
            }
            // Control token (e.g. <s>, </s>, <|im_end|>)
            return;
        }
        if tt == 6 && tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                out.push(b);
                return;
            }
        }
        match self.kind {
            VocabKind::Spm | VocabKind::Gemma4 | VocabKind::WordPiece | VocabKind::Unigram => {
                for ch in tok.chars() {
                    if ch == '\u{2581}' {
                        out.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            VocabKind::Bpe => {
                let lut = gpt2_char_to_byte_lut();
                for ch in tok.chars() {
                    let cp = ch as usize;
                    if cp < lut.len() && lut[cp] != u16::MAX {
                        out.push(lut[cp] as u8);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
    }

    /// The bytes of these tokens as they stand, with the space that starts the first word.
    pub fn decode_raw(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&id| self.token_bytes_ref(id)).copied().collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for (i, &id) in ids.iter().enumerate() {
            let b = self.token_bytes_ref(id);
            let strip_lead = matches!(self.kind, VocabKind::Spm | VocabKind::WordPiece | VocabKind::Unigram)
                && (self.add_space_prefix || self.kind == VocabKind::WordPiece)
                && b.starts_with(b" ")
                && (i == 0 || (i == 1 && self.bos == Some(ids[0])));
            if strip_lead {
                raw.extend_from_slice(&b[1..]);
            } else {
                raw.extend_from_slice(b);
            }
        }
        String::from_utf8(raw).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }
}

/// `\p{L}` (general category L*), or `[\p{L}\p{M}]` with `marks`: the letter class of llama.cpp's
/// pre-tokenizer regexes. `char::is_alphabetic` is the Alphabetic *property* instead, which adds
/// some combining marks (Devanagari / Thai vowel signs) and letter numbers (Roman numerals) but
/// not others (Thai tone marks), so word splits differed from llama.cpp on Indic and Thai text.
fn is_letter(c: char, marks: bool) -> bool {
    use unicode_general_category::{get_general_category, GeneralCategory as G};
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    match get_general_category(c) {
        G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter => true,
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark => marks,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug)]
enum Digits {
    /// `\p{N}`
    One,
    /// `\p{N}{1,3}`
    Left3,
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`
    Right3,
}

#[derive(Clone, Copy, Debug)]
struct Cased {
    digits: Digits,
    /// GPT-4o: a word may end in `(?i:'s|'t|'re|'ve|'m|'ll|'d)`.
    contractions: bool,
    /// GigaChat 4: U and L (see `pre_tokenize_cased`) are told apart by Unicode category, not only in ASCII.
    real_case: bool,
}

/// Hand-written pre-tokenizer matching llama.cpp's adaptation of Mistral's tekken and of GPT-4o's regex:
/// `[^\r\n\p{L}\p{N}]?U*L+ | [^\r\n\p{L}\p{N}]?U+L* | \p{N} | ' '?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+`,
/// where U is a letter or mark that is not `a-z` and L one that is not `A-Z` (llama.cpp approximates `\p{Lu}` and
/// `\p{Ll}` that way, so non-ASCII letters are both). Digits as `cfg.digits` says (tekken: one by one,
/// `tekken-num3`: right-aligned groups of three, GPT-4o: left-aligned); GPT-4o words also take an English
/// contraction suffix, tekken has none.
fn pre_tokenize_cased(text: &str, cfg: Cased) -> Vec<(usize, usize)> {
    use unicode_general_category::GeneralCategory as G;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_end = |idx: usize| if idx < n { chars[idx].0 } else { text.len() };
    let is_l = |i: usize| i < n && is_letter(chars[i].1, false);
    let is_lm = |i: usize| i < n && is_letter(chars[i].1, true);
    let cat = |i: usize| unicode_general_category::get_general_category(chars[i].1);
    let is_up = |i: usize| is_lm(i) && !chars[i].1.is_ascii_lowercase() && (!cfg.real_case || cat(i) != G::LowercaseLetter);
    let is_lo = |i: usize| {
        is_lm(i) && !chars[i].1.is_ascii_uppercase() && (!cfg.real_case || !matches!(cat(i), G::UppercaseLetter | G::TitlecaseLetter))
    };
    let is_n = |i: usize| i < n && chars[i].1.is_numeric();
    let is_ws = |i: usize| i < n && chars[i].1.is_whitespace();
    let is_nl = |i: usize| i < n && (chars[i].1 == '\r' || chars[i].1 == '\n');
    // U*L+ from `s` (the regex backtracks U* until an L follows), and U+L*: the end, if either matches.
    let up_lo = |s: usize| -> Option<usize> {
        let mut u = s;
        while is_up(u) {
            u += 1;
        }
        let mut k = u + 1;
        while k > s {
            k -= 1;
            if is_lo(k) {
                let mut e = k + 1;
                while is_lo(e) {
                    e += 1;
                }
                return Some(e);
            }
        }
        None
    };
    let up_lo2 = |s: usize| -> Option<usize> {
        let mut u = s;
        while is_up(u) {
            u += 1;
        }
        if u == s {
            return None;
        }
        while is_lo(u) {
            u += 1;
        }
        Some(u)
    };

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let prefix = !is_nl(i) && !is_l(i) && !is_n(i);
        let word = [&up_lo as &dyn Fn(usize) -> Option<usize>, &up_lo2].into_iter().find_map(|alt| {
            if prefix {
                alt(i + 1).or_else(|| alt(i))
            } else {
                alt(i)
            }
        });
        if let Some(e) = word {
            i = e;
            if cfg.contractions && i + 1 < n && chars[i].1 == '\'' {
                let c = |k: usize| if i + k < n { chars[i + k].1.to_ascii_lowercase() } else { '\0' };
                if matches!(c(1), 's' | 't' | 'm' | 'd') {
                    i += 2;
                } else if matches!((c(1), c(2)), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    i += 3;
                }
            }
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        if is_n(i) {
            let mut r = 1;
            while is_n(i + r) {
                r += 1;
            }
            i += match cfg.digits {
                Digits::One => 1,
                Digits::Left3 => r.min(3),
                Digits::Right3 if r % 3 == 0 => 3,
                Digits::Right3 => r % 3,
            };
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        // ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        if (chars[i].1 == ' ' && i + 1 < n && !is_ws(i + 1) && !is_l(i + 1) && !is_n(i + 1)) || (!is_ws(i) && !is_l(i) && !is_n(i)) {
            if chars[i].1 == ' ' {
                i += 1;
            }
            while i < n && !is_ws(i) && !is_l(i) && !is_n(i) {
                i += 1;
            }
            while is_nl(i) || (i < n && chars[i].1 == '/') {
                i += 1;
            }
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        // \s*[\r\n]+ | \s+(?!\S) | \s+
        if is_ws(i) {
            let mut j = i;
            let mut last_nl = None;
            while j < n && is_ws(j) {
                if is_nl(j) {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(nl) = last_nl {
                i = nl + 1;
            } else if j < n && j - start > 1 {
                i = j - 1;
            } else {
                i = j;
            }
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        i += 1;
        out.push((byte_end(start), byte_end(i)));
    }
    out
}

/// Spark X2.5's pre-tokenizer. llama.cpp applies its regexes one after the other, each to the pieces the ones before
/// left: single digits, then runs of CJK ideographs and kana, then on the text in between
/// `[ascii punctuation][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ' '?[\p{P}\p{S}]+ | [\r\n] | \s+(?!\S) | \s+`.
/// Text that nothing matches (control characters) stays together as one piece.
fn pre_tokenize_spark(text: &str) -> Vec<(usize, usize)> {
    pre_tokenize_cjk_apart(text, false)
}

/// DeepSeek V3's pre-tokenizer, also Hunyuan's: as `pre_tokenize_spark`, but numbers in groups of up to three digits,
/// `' '?[\p{P}\p{S}]+[\r\n]*` and `\s*[\r\n]+`.
fn pre_tokenize_deepseek3(text: &str) -> Vec<(usize, usize)> {
    pre_tokenize_cjk_apart(text, true)
}

fn pre_tokenize_cjk_apart(text: &str, deepseek: bool) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let is_cjk = |c: char| matches!(c, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{30FF}');
    let is_punct = is_punct_or_symbol;
    let is_nl = |c: char| c == '\r' || c == '\n';

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if chars[i].1.is_numeric() {
            let most = if deepseek { n.min(i + 3) } else { i + 1 };
            let e = (i..most).find(|&j| !chars[j].1.is_numeric()).unwrap_or(most);
            out.push((at(i), at(e)));
            i = e;
            continue;
        }
        let cjk = is_cjk(chars[i].1);
        // The end of this piece: the next digit or change between CJK and other text.
        let end = (i..n).find(|&j| chars[j].1.is_numeric() || is_cjk(chars[j].1) != cjk).unwrap_or(n);
        if cjk {
            out.push((at(i), at(end)));
            i = end;
            continue;
        }
        let run = |from: usize, f: &dyn Fn(char) -> bool| (from..end).find(|&j| !f(chars[j].1)).unwrap_or(end);
        let word = |c: char| is_letter(c, true);
        let mut unmatched = i;
        while i < end {
            let c = chars[i].1;
            let next = |f: &dyn Fn(char) -> bool| i + 1 < end && f(chars[i + 1].1);
            let e = if c.is_ascii_punctuation() && next(&|c| c.is_ascii_alphabetic()) {
                run(i + 1, &|c| c.is_ascii_alphabetic())
            } else if word(c) {
                run(i, &word)
            } else if !is_nl(c) && !is_punct(c) && next(&word) {
                run(i + 1, &word)
            } else if is_punct(c) || (c == ' ' && next(&is_punct)) {
                let e = run(i + 1, &is_punct);
                if deepseek {
                    run(e, &is_nl)
                } else {
                    e
                }
            } else if is_nl(c) && !deepseek {
                i + 1
            } else if c.is_whitespace() {
                // The last space of a run stays with the text after it.
                let e = run(i, &|c| c.is_whitespace());
                if let Some(nl) = (i..e).rev().find(|&j| deepseek && is_nl(chars[j].1)) {
                    nl + 1
                } else if e < end && e - i > 1 {
                    e - 1
                } else {
                    e
                }
            } else {
                i += 1;
                continue;
            };
            if unmatched < i {
                out.push((at(unmatched), at(i)));
            }
            out.push((at(i), at(e)));
            i = e;
            unmatched = e;
        }
        if unmatched < end {
            out.push((at(unmatched), at(end)));
        }
    }
    out
}

/// Flint 1.1's pre-tokenizer: numbers in groups of up to three digits, then runs of CJK ideographs and kana, then on the
/// text in between `W1C? | W2C? | ' '?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+`, where W1 / W2 are
/// `[^\r\n\p{L}\p{N}]?U*L+` / `[^\r\n\p{L}\p{N}]?U+L*`, U is a letter that is not lowercase or a mark, L one that is not
/// uppercase or a mark, and C an English contraction. Text that nothing matches stays together as one piece.
fn pre_tokenize_flint(text: &str) -> Vec<(usize, usize)> {
    use unicode_general_category::{get_general_category, GeneralCategory as G};
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let is_cjk = |c: char| matches!(c, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}');
    let is_nl = |c: char| c == '\r' || c == '\n';
    let lower = |c: char| is_letter(c, true) && get_general_category(c) != G::UppercaseLetter;
    let upper = |c: char| is_letter(c, true) && get_general_category(c) != G::LowercaseLetter;

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if chars[i].1.is_numeric() {
            let e = (i..n.min(i + 3)).find(|&j| !chars[j].1.is_numeric()).unwrap_or(n.min(i + 3));
            out.push((at(i), at(e)));
            i = e;
            continue;
        }
        let cjk = is_cjk(chars[i].1);
        // The end of this piece: the next digit or change between CJK and other text.
        let end = (i..n).find(|&j| chars[j].1.is_numeric() || is_cjk(chars[j].1) != cjk).unwrap_or(n);
        if cjk {
            out.push((at(i), at(end)));
            i = end;
            continue;
        }
        let run = |from: usize, f: &dyn Fn(char) -> bool| (from..end).find(|&j| !f(chars[j].1)).unwrap_or(end);
        let contraction = |e: usize| -> usize {
            let c = |k: usize| if e + k < end { chars[e + k].1.to_ascii_lowercase() } else { '\0' };
            match (c(0), c(1), c(2)) {
                ('\'', 's' | 't' | 'm' | 'd', _) => e + 2,
                ('\'', 'r' | 'v', 'e') | ('\'', 'l', 'l') => e + 3,
                _ => e,
            }
        };
        let w1 = |s: usize| -> Option<usize> {
            let u = run(s, &upper);
            let from = if u < end && lower(chars[u].1) {
                u
            } else {
                // Gives back characters until one of them can start L+.
                (s..u).rev().find(|&k| lower(chars[k].1))?
            };
            Some(contraction(run(from, &lower).max(from + 1)))
        };
        let w2 = |s: usize| -> Option<usize> {
            let u = run(s, &upper);
            (u > s).then(|| contraction(run(u, &lower)))
        };
        let mut unmatched = i;
        while i < end {
            let c = chars[i].1;
            let lead = !is_nl(c) && !is_letter(c, false);
            let word = |alt: &dyn Fn(usize) -> Option<usize>| if lead { alt(i + 1).or_else(|| alt(i)) } else { alt(i) };
            let sym = |k: usize| k < end && is_punct_or_symbol(chars[k].1);
            let e = if let Some(e) = word(&w1).or_else(|| word(&w2)) {
                e
            } else if sym(i) || (c == ' ' && sym(i + 1)) {
                run(run(i + 1, &is_punct_or_symbol), &is_nl)
            } else if c.is_whitespace() {
                let e = run(i, &|c| c.is_whitespace());
                match (i..e).rev().find(|&k| is_nl(chars[k].1)) {
                    Some(nl) => nl + 1,
                    // The last space of a run stays with the text after it.
                    None if e < end && e - i > 1 => e - 1,
                    None => e,
                }
            } else {
                i += 1;
                continue;
            };
            if unmatched < i {
                out.push((at(unmatched), at(i)));
            }
            out.push((at(i), at(e)));
            i = e;
            unmatched = e;
        }
        if unmatched < end {
            out.push((at(unmatched), at(end)));
        }
    }
    out
}

/// Raon-1's pre-tokenizer, which keeps words of a line together: `' '?C+ | ' '?W(' 'W)* | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) |
/// ' '?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+`, where C is a CJK ideograph or kana and W a run of other
/// letters, each with its marks.
fn pre_tokenize_raon(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let is_cjk = |c: char| matches!(c, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}');
    let is_nl = |c: char| c == '\r' || c == '\n';
    let letter = |c: char| is_letter(c, false) && !is_cjk(c);
    let symbol = |c: char| !c.is_whitespace() && !is_letter(c, false) && !c.is_numeric();
    let run = |from: usize, f: &dyn Fn(char) -> bool| (from..n).find(|&j| !f(chars[j].1)).unwrap_or(n);
    // End of a word at `s`, or `s`.
    let word = |s: usize| {
        if s < n && letter(chars[s].1) {
            run(s, &|c| is_letter(c, true) && !is_cjk(c))
        } else {
            s
        }
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i].1;
        let s = if c == ' ' && i + 1 < n && !chars[i + 1].1.is_whitespace() {
            i + 1
        } else {
            i
        };
        let first = chars[s].1;
        let e = if is_cjk(first) {
            run(s, &is_cjk)
        } else if letter(first) {
            let mut e = word(s);
            while e < n && chars[e].1 == ' ' && word(e + 1) > e + 1 {
                e = word(e + 1);
            }
            e
        } else if c.is_numeric() {
            let digits = run(i, &|c| c.is_numeric()) - i;
            i + if digits % 3 == 0 { 3 } else { digits % 3 }
        } else if symbol(first) {
            run(run(s, &symbol), &|c| is_nl(c) || c == '/')
        } else {
            // White space, of which a last space stays with the text after it.
            let e = run(i, &|c| c.is_whitespace());
            match (i..e).rev().find(|&k| is_nl(chars[k].1)) {
                Some(nl) => nl + 1,
                None if e < n && e - i > 1 => e - 1,
                None => e,
            }
        };
        out.push((at(i), at(e)));
        i = e;
    }
    out
}

/// `\p{P}` or `\p{S}`.
fn is_punct_or_symbol(c: char) -> bool {
    use unicode_general_category::{get_general_category, GeneralCategory as G};
    matches!(
        get_general_category(c),
        G::ConnectorPunctuation
            | G::DashPunctuation
            | G::OpenPunctuation
            | G::ClosePunctuation
            | G::InitialPunctuation
            | G::FinalPunctuation
            | G::OtherPunctuation
            | G::MathSymbol
            | G::CurrencySymbol
            | G::ModifierSymbol
            | G::OtherSymbol
    )
}

/// StarCoder's: every digit alone, GPT-2's rule for the text between them.
fn pre_tokenize_refact(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut words = |from: usize, to: usize| out.extend(pre_tokenize_gpt2(&text[from..to]).into_iter().map(|(a, b)| (from + a, from + b)));
    let mut from = 0;
    for (i, c) in text.char_indices().filter(|(_, c)| c.is_numeric()) {
        words(from, i);
        from = i + c.len_utf8();
        words(i, from);
    }
    words(from, text.len());
    out
}

/// GPT-2's pre-tokenizer: `'s|'t|'re|'ve|'m|'ll|'d | ' '?\p{L}+ | ' '?\p{N}+ | ' '?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+`.
fn pre_tokenize_gpt2(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let class = |c: char| {
        if c.is_whitespace() {
            0
        } else if is_letter(c, false) {
            1
        } else if c.is_numeric() {
            2
        } else {
            3
        }
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = |k: usize| if i + k < n { chars[i + k].1 } else { '\0' };
        let e = match (c(0), c(1), c(2)) {
            ('\'', 's' | 't' | 'm' | 'd', _) => i + 2,
            ('\'', 'r' | 'v', 'e') | ('\'', 'l', 'l') => i + 3,
            _ => {
                let s = if c(0) == ' ' && i + 1 < n && class(c(1)) != 0 { i + 1 } else { i };
                let kind = class(chars[s].1);
                let e = (s..n).find(|&j| class(chars[j].1) != kind).unwrap_or(n);
                // The last space of a run stays with the text after it.
                if kind == 0 && e < n && e - i > 1 {
                    e - 1
                } else {
                    e
                }
            }
        };
        out.push((at(i), at(e)));
        i = e;
    }
    out
}

/// Hand-written pre-tokenizer matching the Qwen2 / Qwen3.5 / Llama-3 byte-level BPE regexes.
fn pre_tokenize_bpe(text: &str, llama3: bool, marks_are_letters: bool, digits_first: bool) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_end = |idx: usize| if idx < n { chars[idx].0 } else { text.len() };
    let is_l = |i: usize| i < n && is_letter(chars[i].1, marks_are_letters);
    // \p{N} = Nd | Nl | No, which is exactly char::is_numeric.
    let is_n = |i: usize| i < n && chars[i].1.is_numeric();
    let is_ws = |i: usize| i < n && chars[i].1.is_whitespace();
    let is_nl = |i: usize| i < n && (chars[i].1 == '\r' || chars[i].1 == '\n');

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if chars[i].1 == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            let c2 = if i + 2 < n {
                Some(chars[i + 2].1.to_ascii_lowercase())
            } else {
                None
            };
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push((byte_end(start), byte_end(i + 2)));
                i += 2;
                continue;
            }
            if matches!((c1, c2), ('r', Some('e')) | ('v', Some('e')) | ('l', Some('l'))) {
                out.push((byte_end(start), byte_end(i + 3)));
                i += 3;
                continue;
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_l(i) {
            i += 1;
            while is_l(i) {
                i += 1;
            }
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        if !is_nl(i) && !is_n(i) && i + 1 < n && is_l(i + 1) {
            i += 2;
            while is_l(i) {
                i += 1;
            }
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        // 3. \p{N} (Qwen2) or \p{N}{1,3} (Llama3)
        if is_n(i) {
            let lim = if llama3 { 3 } else { 1 };
            let mut k = 1;
            while k < lim && is_n(i + k) {
                k += 1;
            }
            i += k;
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
        if (chars[i].1 == ' ' && i + 1 < n && !is_ws(i + 1) && !is_l(i + 1) && !is_n(i + 1)) || (!is_ws(i) && !is_l(i) && !is_n(i)) {
            if chars[i].1 == ' ' {
                i += 1;
            }
            while i < n && !is_ws(i) && !is_l(i) && !is_n(i) {
                i += 1;
            }
            while is_nl(i) {
                i += 1;
            }
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if is_ws(i) {
            let mut j = i;
            let mut last_nl = None;
            while j < n && is_ws(j) {
                if is_nl(j) {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(nl) = last_nl {
                i = nl + 1;
            } else if j < n && j - start > 1 && !(digits_first && is_n(j)) {
                // \s+(?!\S): leave last space for the next token
                i = j - 1;
            } else {
                i = j;
            }
            out.push((byte_end(start), byte_end(i)));
            continue;
        }
        i += 1;
        out.push((byte_end(start), byte_end(i)));
    }
    out
}

#[derive(Default)]
pub struct IncrementalDetokenizer {
    buf: Vec<u8>,
    /// `push_token` puts `CALL_MARK` before the text of these tokens.
    call_tokens: Option<[u32; 2]>,
}

impl IncrementalDetokenizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the tokens that open and close a tool call.
    pub fn marking(call_tokens: Option<[u32; 2]>) -> Self {
        Self {
            call_tokens,
            ..Self::default()
        }
    }

    /// `push` for the token `id` with the text `bytes`.
    pub fn push_token(&mut self, id: u32, bytes: &[u8]) -> String {
        if self.call_tokens.is_some_and(|t| t.contains(&id)) {
            let mut marked = CALL_MARK.to_string().into_bytes();
            marked.extend_from_slice(bytes);
            return self.push(&marked);
        }
        self.push(bytes)
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(std::str::from_utf8(&self.buf[..valid]).unwrap());
                        self.buf.drain(..valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.buf.drain(..err_len);
                    } else {
                        // Incomplete multi-byte sequence at end; wait for next chunk
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

#[cfg(test)]
mod tekken_tests {
    use super::{pre_tokenize_cased, Cased, Digits};

    fn split(text: &str, num3: bool) -> Vec<&str> {
        let digits = if num3 { Digits::Right3 } else { Digits::One };
        pre_tokenize_cased(
            text,
            Cased {
                digits,
                contractions: false,
                real_case: false,
            },
        )
        .into_iter()
        .map(|(s, e)| &text[s..e])
        .collect()
    }

    // Splits as llama.cpp's tekken / tekken-num3 regexes make them (checked against libllama on NemoChonk's vocab).
    #[test]
    fn tekken_splits_like_llama_cpp() {
        assert_eq!(split("12345 1234567", true), ["12", "345", " ", "1", "234", "567"]);
        assert_eq!(split("123", false), ["1", "2", "3"]);
        assert_eq!(split("}\n\n/// x", true), ["}\n\n///", " x"]);
        assert_eq!(split("Ocak'ta it's", true), ["Ocak", "'ta", " it", "'s"]);
        assert_eq!(split("getHTTPResponse HTTP", true), ["get", "HTTPResponse", " HTTP"]);
        assert_eq!(split("ÇALIŞMA şöyle Größe", true), ["ÇALIŞ", "MA", " şöyle", " Größe"]);
        assert_eq!(split("a  b\r\n\r\nc", true), ["a", " ", " b", "\r\n\r\n", "c"]);
    }

    // GPT-4o (inkling2): English contraction suffix on words, digits in left-aligned groups of three.
    #[test]
    fn gpt4o_splits_like_llama_cpp() {
        let text = "It's 1234567 we'LL";
        let pieces: Vec<&str> = pre_tokenize_cased(
            text,
            Cased {
                digits: Digits::Left3,
                contractions: true,
                real_case: false,
            },
        )
        .into_iter()
        .map(|(s, e)| &text[s..e])
        .collect();
        assert_eq!(pieces, ["It's", " ", "123", "456", "7", " we'LL"]);
    }

    // MiniCPM5 splits digits off first, so the whitespace before a digit stays one piece.
    #[test]
    fn minicpm5_keeps_whitespace_before_digits() {
        let text = "a  1 b  c";
        let pieces: Vec<&str> = super::pre_tokenize_bpe(text, true, false, true)
            .into_iter()
            .map(|(s, e)| &text[s..e])
            .collect();
        assert_eq!(pieces, ["a", "  ", "1", " b", " ", " c"]);
    }

    // Spark X2.5: single digits, CJK runs apart, a newline alone, ASCII punctuation sticks to the word after it.
    #[test]
    fn refact_splits_every_digit() {
        let t = "abc 123 x9y  z";
        let parts: Vec<&str> = super::pre_tokenize_refact(t).into_iter().map(|(a, b)| &t[a..b]).collect();
        assert_eq!(parts, ["abc", " ", "1", "2", "3", " x", "9", "y", " ", " z"]);
    }

    #[test]
    fn spark_splits_like_llama_cpp() {
        let split = |t: &'static str| -> Vec<&str> { super::pre_tokenize_spark(t).into_iter().map(|(s, e)| &t[s..e]).collect() };
        assert_eq!(split("It's 123  x"), ["It", "'s", " ", "1", "2", "3", " ", " x"]);
        assert_eq!(split("a\n\n  b);\n"), ["a", "\n", "\n", " ", " b", ");", "\n"]);
        assert_eq!(split("你好 world。ok"), ["你好", " world", "。", "ok"]);
        assert_eq!(split("foo.bar == -x"), ["foo", ".bar", " ==", " -", "x"]);
        assert_eq!(split("a \u{1}\u{2}1"), ["a", " ", "\u{1}\u{2}", "1"]);
    }

    #[test]
    fn deepseek3_splits_like_llama_cpp() {
        let split = |t: &'static str| -> Vec<&str> { super::pre_tokenize_deepseek3(t).into_iter().map(|(s, e)| &t[s..e]).collect() };
        assert_eq!(
            split("It's 12345 (ok);\n\n  b"),
            ["It", "'s", " ", "123", "45", " (", "ok", ");\n\n", " ", " b"]
        );
        assert_eq!(split("a \n \n  b"), ["a", " \n \n", " ", " b"]);
        assert_eq!(split("你好 world。ok"), ["你好", " world", "。", "ok"]);
        assert_eq!(split("x_y .foo"), ["x", "_y", " .", "foo"]);
    }

    #[test]
    fn gigachat_and_raon_split_like_llama_cpp() {
        let cfg = super::Cased {
            digits: super::Digits::Left3,
            contractions: true,
            real_case: true,
        };
        let split = |t: &'static str| -> Vec<&str> { super::pre_tokenize_cased(t, cfg).into_iter().map(|(s, e)| &t[s..e]).collect() };
        assert_eq!(split("ПриветМир it's 12345"), ["Привет", "Мир", " it's", " ", "123", "45"]);
        let split = |t: &'static str| -> Vec<&str> { super::pre_tokenize_raon(t).into_iter().map(|(s, e)| &t[s..e]).collect() };
        assert_eq!(
            split("The cat sat, ok  now\n x"),
            ["The cat sat", ",", " ok", " ", " now", "\n", " x"]
        );
        assert_eq!(split("12345 a漢字b"), ["12", "345", " a", "漢字", "b"]);
        assert_eq!(split("a //\n\n  b"), ["a", " //\n\n", " ", " b"]);
    }

    #[test]
    fn flint_and_gpt2_split_like_llama_cpp() {
        let split = |t: &'static str| -> Vec<&str> { super::pre_tokenize_flint(t).into_iter().map(|(s, e)| &t[s..e]).collect() };
        assert_eq!(split("It's helloWorld 12345"), ["It's", " hello", "World", " ", "123", "45"]);
        assert_eq!(split("HTTPServer ÇOK iyi"), ["HTTPServer", " ÇOK", " iyi"]);
        assert_eq!(split("a\n\n  b);\nx"), ["a", "\n\n", " ", " b", ");\n", "x"]);
        assert_eq!(split("你好 world。ok"), ["你好", " world", "。ok"]);
        let split = |t: &'static str| -> Vec<&str> { super::pre_tokenize_gpt2(t).into_iter().map(|(s, e)| &t[s..e]).collect() };
        assert_eq!(
            split("It's 12345  x\n\ny!?"),
            ["It", "'s", " 12345", " ", " x", "\n", "\n", "y", "!?"]
        );
    }
}
