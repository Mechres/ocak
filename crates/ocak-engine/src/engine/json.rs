//! JSON mode: masks the tokens that would break the grammar.

use super::*;

/// JSON-mode grammar that only starts after the reasoning block: when the prompt ends inside an
/// open `<think>` (templates that open it for the model), the model must be free to think and
/// to emit `</think>`; the JSON constraint applies to the answer after it.
enum JsonG {
    Free(JsonGrammar),
    Schema(ocak_tok::SchemaGrammar),
}

impl JsonG {
    fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        match self {
            JsonG::Free(g) => g.mask_logits(tok, logits),
            JsonG::Schema(g) => g.mask_logits(tok, logits),
        }
    }
    fn feed_byte(&mut self, b: u8) {
        match self {
            JsonG::Free(g) => {
                g.feed_byte(b);
            }
            JsonG::Schema(g) => {
                g.feed_byte(b);
            }
        }
    }
}

pub(super) struct JsonGate {
    g: JsonG,
    /// `</think>` id while the generation is still inside the reasoning block.
    wait_close: Option<u32>,
}

impl JsonGate {
    pub(super) fn new(prompt_in_think: bool, think_close: Option<u32>, schema: Option<&serde_json::Value>) -> Self {
        let g = match schema.map(ocak_tok::SchemaGrammar::new) {
            Some(Ok(g)) => JsonG::Schema(g),
            Some(Err(e)) => {
                eprintln!("ocak: json_schema not enforced ({e}); constraining to a JSON object");
                JsonG::Free(JsonGrammar::new_object())
            }
            None => JsonG::Free(JsonGrammar::new_object()),
        };
        Self {
            g,
            wait_close: think_close.filter(|_| prompt_in_think),
        }
    }

    pub(super) fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        if self.wait_close.is_none() {
            self.g.mask_logits(tok, logits);
        }
    }

    pub(super) fn observe(&mut self, id: u32, bytes: &[u8]) {
        match self.wait_close {
            Some(close) => {
                if id == close {
                    self.wait_close = None;
                }
            }
            None => {
                for &b in bytes {
                    self.g.feed_byte(b);
                }
            }
        }
    }
}
