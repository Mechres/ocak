//! JSON-schema-constrained decoding (OpenAI `response_format: json_schema`).
//!
//! A schema subset is compiled to an NFA over bytes (properties in declared order, so the language
//! is regular), run lazily as a DFA with per-state vocabulary masks. Supported: `type` (string,
//! number, integer, boolean, null, object, array, or a list of them), `enum`, `const`, `anyOf` /
//! `oneOf`, `properties` + `required`, `items` with `minItems` / `maxItems`, local `$ref`
//! (`#/$defs/..`, `#/definitions/..`, to a bounded depth), `nullable`, an `allOf` of one schema, `pattern`, `format`,
//! `minLength` / `maxLength` and the bounds of numbers (see `text`). Unknown keywords are ignored; objects never gain
//! properties the schema does not declare. An object schema without `properties` accepts any JSON object (nested to a
//! bounded depth), or one with values as `additionalProperties` says (any values where that schema is recursive).
use crate::Tokenizer;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

mod text;

#[derive(Clone, Copy, Default)]
struct ByteSet([u64; 4]);

impl ByteSet {
    fn range(lo: u8, hi: u8) -> Self {
        let mut s = Self::default();
        for b in lo..=hi {
            s.0[(b >> 6) as usize] |= 1 << (b & 63);
        }
        s
    }
    fn of(bytes: &[u8]) -> Self {
        let mut s = Self::default();
        for &b in bytes {
            s.0[(b >> 6) as usize] |= 1 << (b & 63);
        }
        s
    }
    fn union(mut self, o: Self) -> Self {
        for i in 0..4 {
            self.0[i] |= o.0[i];
        }
        self
    }
    fn without(mut self, bytes: &[u8]) -> Self {
        for &b in bytes {
            self.0[(b >> 6) as usize] &= !(1 << (b & 63));
        }
        self
    }
    fn has(&self, b: u8) -> bool {
        self.0[(b >> 6) as usize] >> (b & 63) & 1 != 0
    }
}

const MAX_NFA_STATES: usize = 400_000;
const MAX_REF_DEPTH: usize = 6;
const ANY_DEPTH: usize = 3;
const WS_MAX: usize = 8;

#[derive(Default)]
struct Nfa {
    edges: Vec<Vec<(ByteSet, u32)>>,
    eps: Vec<Vec<u32>>,
}

type Res<T> = Result<T, String>;

impl Nfa {
    fn state(&mut self) -> Res<u32> {
        if self.edges.len() >= MAX_NFA_STATES {
            return Err("schema is too large".into());
        }
        self.edges.push(Vec::new());
        self.eps.push(Vec::new());
        Ok(self.edges.len() as u32 - 1)
    }
    fn set(&mut self, set: ByteSet, next: u32) -> Res<u32> {
        let s = self.state()?;
        self.edges[s as usize].push((set, next));
        Ok(s)
    }
    fn lit(&mut self, bytes: &[u8], next: u32) -> Res<u32> {
        let mut n = next;
        for &b in bytes.iter().rev() {
            n = self.set(ByteSet::of(&[b]), n)?;
        }
        Ok(n)
    }
    fn alt(&mut self, starts: &[u32]) -> Res<u32> {
        if starts.len() == 1 {
            return Ok(starts[0]);
        }
        let s = self.state()?;
        self.eps[s as usize].extend_from_slice(starts);
        Ok(s)
    }
    fn opt(&mut self, body: u32, next: u32) -> Res<u32> {
        self.alt(&[body, next])
    }
    fn ws(&mut self, next: u32) -> Res<u32> {
        let w = ByteSet::of(b" \t\n\r");
        let mut cur = next;
        for _ in 0..WS_MAX {
            let step = self.set(w, cur)?;
            cur = self.alt(&[step, next])?;
        }
        Ok(cur)
    }
    fn digits(&mut self, next: u32) -> Res<u32> {
        // [0-9]+
        let hub = self.state()?;
        let d = ByteSet::range(b'0', b'9');
        self.edges[hub as usize].push((d, hub));
        self.eps[hub as usize].push(next);
        self.set(d, hub)
    }

    fn integer(&mut self, next: u32) -> Res<u32> {
        // -?(0|[1-9][0-9]*)
        let after_digits = {
            let hub = self.state()?;
            self.edges[hub as usize].push((ByteSet::range(b'0', b'9'), hub));
            self.eps[hub as usize].push(next);
            hub
        };
        let nonzero = self.set(ByteSet::range(b'1', b'9'), after_digits)?;
        let zero = self.set(ByteSet::of(b"0"), next)?;
        let body = self.alt(&[zero, nonzero])?;
        let minus = self.set(ByteSet::of(b"-"), body)?;
        self.alt(&[minus, body])
    }

    fn number(&mut self, next: u32) -> Res<u32> {
        // integer (\.[0-9]+)? ([eE][+-]?[0-9]+)?
        let exp_digits = self.digits(next)?;
        let sign = self.set(ByteSet::of(b"+-"), exp_digits)?;
        let after_e = self.alt(&[sign, exp_digits])?;
        let e = self.set(ByteSet::of(b"eE"), after_e)?;
        let exp_opt = self.opt(e, next)?;
        let frac_digits = self.digits(exp_opt)?;
        let dot = self.set(ByteSet::of(b"."), frac_digits)?;
        let frac_opt = self.opt(dot, exp_opt)?;
        self.integer(frac_opt)
    }

    /// A JSON string including its quotes.
    fn string(&mut self, next: u32) -> Res<u32> {
        let body = self.state()?;
        let close = self.set(ByteSet::of(b"\""), next)?;
        self.eps[body as usize].push(close);
        let plain = ByteSet::range(0x20, 0x7F).without(b"\"\\");
        self.edges[body as usize].push((plain, body));
        // escapes
        let hex = ByteSet::range(b'0', b'9')
            .union(ByteSet::range(b'a', b'f'))
            .union(ByteSet::range(b'A', b'F'));
        let h4 = {
            let mut n = body;
            for _ in 0..4 {
                n = self.set(hex, n)?;
            }
            n
        };
        let esc_u = self.set(ByteSet::of(b"u"), h4)?;
        let esc_simple = self.set(ByteSet::of(b"\"\\/bfnrt"), body)?;
        let esc = self.alt(&[esc_u, esc_simple])?;
        let bs = self.set(ByteSet::of(b"\\"), esc)?;
        self.eps[body as usize].push(bs);
        // UTF-8 sequences
        let cont = ByteSet::range(0x80, 0xBF);
        let c1 = self.set(cont, body)?;
        let c2 = self.set(cont, c1)?;
        let seqs: [(ByteSet, ByteSet, usize); 7] = [
            (ByteSet::range(0xC2, 0xDF), cont, 0),
            (ByteSet::of(&[0xE0]), ByteSet::range(0xA0, 0xBF), 1),
            (ByteSet::range(0xE1, 0xEC).union(ByteSet::range(0xEE, 0xEF)), cont, 1),
            (ByteSet::of(&[0xED]), ByteSet::range(0x80, 0x9F), 1),
            (ByteSet::of(&[0xF0]), ByteSet::range(0x90, 0xBF), 2),
            (ByteSet::range(0xF1, 0xF3), cont, 2),
            (ByteSet::of(&[0xF4]), ByteSet::range(0x80, 0x8F), 2),
        ];
        for (lead, second, extra) in seqs {
            let tail = match extra {
                0 => body,
                1 => c1,
                _ => c2,
            };
            let mid = self.set(second, tail)?;
            let l = self.set(lead, mid)?;
            self.eps[body as usize].push(l);
        }
        self.set(ByteSet::of(b"\""), body)
    }
}

struct Compiler<'a> {
    nfa: Nfa,
    root: &'a Value,
}

impl<'a> Compiler<'a> {
    fn resolve(&self, schema: &'a Value, depth: usize) -> Res<&'a Value> {
        let mut cur = schema;
        let mut d = depth;
        while let Some(r) = cur.get("$ref").and_then(|v| v.as_str()) {
            let path = r.strip_prefix('#').ok_or_else(|| format!("unsupported $ref {r}"))?;
            let target = if path.is_empty() {
                Some(self.root)
            } else {
                self.root.pointer(path)
            };
            cur = target.ok_or_else(|| format!("unresolved $ref {r}"))?;
            d += 1;
            if d > depth + MAX_REF_DEPTH {
                return Err(format!("$ref {r} nests too deeply"));
            }
        }
        Ok(cur)
    }

    /// The schemas that `value` reads inside `schema`.
    fn parts(&self, schema: &'a Value) -> Vec<&'a Value> {
        if let Some(r) = schema.get("$ref").and_then(|v| v.as_str()) {
            let target = r.strip_prefix('#').and_then(|path| self.root.pointer(path));
            return target.into_iter().collect();
        }
        let props = schema.get("properties").and_then(|v| v.as_object()).filter(|p| !p.is_empty());
        let mut out: Vec<&Value> = props.into_iter().flat_map(|p| p.values()).collect();
        for key in ["anyOf", "oneOf", "allOf"] {
            out.extend(schema.get(key).and_then(|v| v.as_array()).into_iter().flatten());
        }
        out.extend(schema.get("items"));
        if props.is_none() {
            out.extend(schema.get("additionalProperties"));
        }
        out
    }

    /// Whether `schema`, or one that it leads to, contains itself.
    fn recurses(&self, schema: &'a Value) -> bool {
        // True while the schemas inside are being looked at.
        let mut open: HashMap<*const Value, bool> = HashMap::new();
        let mut todo = vec![(schema, false)];
        while let Some((s, done)) = todo.pop() {
            let key: *const Value = s;
            if done {
                open.insert(key, false);
                continue;
            }
            match open.get(&key) {
                Some(true) => return true,
                Some(false) => continue,
                None => {}
            }
            open.insert(key, true);
            todo.push((s, true));
            todo.extend(self.parts(s).into_iter().map(|p| (p, false)));
        }
        false
    }

    /// `(body)*` then `next`: `body(self, back)` builds one iteration that ends in `back`.
    fn repeat(&mut self, next: u32, body: &dyn Fn(&mut Self, u32) -> Res<u32>) -> Res<u32> {
        let hub = self.nfa.state()?;
        let b = body(self, hub)?;
        self.nfa.eps[hub as usize].extend_from_slice(&[b, next]);
        Ok(hub)
    }

    fn any_value(&mut self, depth: usize, next: u32) -> Res<u32> {
        let mut alts = vec![
            self.nfa.string(next)?,
            self.nfa.number(next)?,
            self.nfa.lit(b"true", next)?,
            self.nfa.lit(b"false", next)?,
            self.nfa.lit(b"null", next)?,
        ];
        if depth > 0 {
            alts.push(self.any_array(depth - 1, next)?);
            alts.push(self.any_object(depth - 1, next)?);
        }
        self.nfa.alt(&alts)
    }

    fn any_array(&mut self, depth: usize, next: u32) -> Res<u32> {
        let close = self.nfa.lit(b"]", next)?;
        let close_ws = self.nfa.ws(close)?;
        let rest = self.repeat(close_ws, &|c, back| {
            // , ws value ws  -> back
            let after = c.nfa.ws(back)?;
            let v = c.any_value(depth, after)?;
            let w = c.nfa.ws(v)?;
            c.nfa.lit(b",", w)
        })?;
        let first = self.any_value(depth, rest)?;
        let first_ws = self.nfa.ws(first)?;
        let nonempty = first_ws;
        let open_body = self.nfa.alt(&[nonempty, close_ws])?;
        let open_ws = self.nfa.ws(open_body)?;
        self.nfa.lit(b"[", open_ws)
    }

    fn any_object(&mut self, depth: usize, next: u32) -> Res<u32> {
        self.map(next, &|c, back| c.any_value(depth, back))
    }

    /// An object with any keys; `value` builds one value.
    fn map(&mut self, next: u32, value: &dyn Fn(&mut Self, u32) -> Res<u32>) -> Res<u32> {
        let close = self.nfa.lit(b"}", next)?;
        let close_ws = self.nfa.ws(close)?;
        let kv = |c: &mut Self, back: u32| -> Res<u32> {
            let v = value(c, back)?;
            let vw = c.nfa.ws(v)?;
            let colon = c.nfa.lit(b":", vw)?;
            let cw = c.nfa.ws(colon)?;
            c.nfa.string(cw)
        };
        let rest = self.repeat(close_ws, &|c, back| {
            let after = c.nfa.ws(back)?;
            let k = kv(c, after)?;
            let w = c.nfa.ws(k)?;
            c.nfa.lit(b",", w)
        })?;
        let first = kv(self, rest)?;
        let first_ws = self.nfa.ws(first)?;
        let open_body = self.nfa.alt(&[first_ws, close_ws])?;
        let open_ws = self.nfa.ws(open_body)?;
        self.nfa.lit(b"{", open_ws)
    }

    fn typed(&mut self, ty: &str, schema: &'a Value, depth: usize, next: u32) -> Res<u32> {
        match ty {
            "string" => self.nfa.string_as(schema, next),
            "integer" => self.nfa.number_as(schema, true, next),
            "number" => self.nfa.number_as(schema, false, next),
            "boolean" => {
                let t = self.nfa.lit(b"true", next)?;
                let f = self.nfa.lit(b"false", next)?;
                self.nfa.alt(&[t, f])
            }
            "null" => self.nfa.lit(b"null", next),
            "array" => self.array(schema, depth, next),
            "object" => self.object(schema, depth, next),
            other => Err(format!("unsupported type {other:?}")),
        }
    }

    fn array(&mut self, schema: &'a Value, depth: usize, next: u32) -> Res<u32> {
        let Some(items) = schema.get("items").filter(|v| v.is_object()) else {
            return self.any_array(ANY_DEPTH.saturating_sub(1), next);
        };
        let min = schema.get("minItems").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let max = schema.get("maxItems").and_then(|v| v.as_u64()).map(|m| m as usize);
        if min > 64 || max.is_some_and(|m| m > 64) {
            return Err("minItems / maxItems above 64 are not supported".into());
        }
        if max.is_some_and(|m| m < min) {
            return Err("maxItems < minItems".into());
        }
        let close = self.nfa.lit(b"]", next)?;
        let close_ws = self.nfa.ws(close)?;
        // After `n` items: more items are optional up to `max`.
        // Build backwards: tail(count) = state expecting a ',' item or the closing bracket.
        let item_ws = |c: &mut Self, back: u32| -> Res<u32> {
            let after = c.nfa.ws(back)?;
            let v = c.value(items, depth + 1, after)?;
            c.nfa.ws(v)
        };
        // With min == 0 the first item is prepended outside the optional tail, so it counts as one.
        let n_opt = max.map_or(0, |m| m.saturating_sub(min.max(1)));
        // Trailing optional items (each preceded by a comma).
        let mut tail = close_ws;
        if max.is_none() {
            tail = self.repeat(close_ws, &|c, back| {
                let it = item_ws(c, back)?;
                c.nfa.lit(b",", it)
            })?;
        } else {
            for _ in 0..n_opt {
                let it = item_ws(self, tail)?;
                let comma = self.nfa.lit(b",", it)?;
                tail = self.nfa.opt(comma, close_ws)?;
            }
        }
        // Required items: first without a comma, the rest with one.
        let mut cur = tail;
        for i in (0..min).rev() {
            let it = item_ws(self, cur)?;
            cur = if i == 0 { it } else { self.nfa.lit(b",", it)? };
        }
        let body = if min == 0 {
            // empty array, or first item followed by the optional tail
            if max == Some(0) {
                close_ws
            } else {
                let first = item_ws(self, tail)?;
                self.nfa.alt(&[first, close_ws])?
            }
        } else {
            cur
        };
        let open_ws = self.nfa.ws(body)?;
        self.nfa.lit(b"[", open_ws)
    }

    fn object(&mut self, schema: &'a Value, depth: usize, next: u32) -> Res<u32> {
        let Some(props) = schema.get("properties").and_then(|v| v.as_object()).filter(|p| !p.is_empty()) else {
            let values = schema.get("additionalProperties");
            // A recursive schema cannot be followed to its end (a map builds its values twice, so each level would double):
            // such a map takes any values.
            let typed = values.filter(|v| v.as_object().is_some_and(|o| !o.is_empty()) && !self.recurses(v));
            if let Some(v) = typed {
                return self.map(next, &|c, back| {
                    let after = c.nfa.ws(back)?;
                    c.value(v, depth + 1, after)
                });
            }
            return self.any_object(ANY_DEPTH.saturating_sub(1), next);
        };
        let required: std::collections::HashSet<&str> = schema
            .get("required")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        let keys: Vec<(&String, &Value)> = props.iter().collect();
        // Up to here, a property can be the first one in the object.
        let last_first = keys.iter().position(|(k, _)| required.contains(k.as_str())).unwrap_or(keys.len());
        let close = self.nfa.lit(b"}", next)?;
        // From the last property back (a schema can have more of them than the stack has room for): the states before the
        // rest of the properties when nothing (`open`) or something (`rest`) was written already.
        let mut rest = self.nfa.ws(close)?;
        let mut open = rest;
        for (idx, &(name, sub)) in keys.iter().enumerate().rev() {
            let is_req = required.contains(name.as_str());
            // [,] ws "name" ws : ws value ws  -> rest
            let after_val = self.nfa.ws(rest)?;
            let v = self.value(sub, depth + 1, after_val)?;
            let colon_ws = self.nfa.ws(v)?;
            let colon = self.nfa.lit(b":", colon_ws)?;
            let after_key = self.nfa.ws(colon)?;
            let key_json = serde_json::to_string(name).map_err(|e| e.to_string())?;
            let key = self.nfa.lit(key_json.as_bytes(), after_key)?;
            if idx <= last_first {
                open = if is_req { key } else { self.nfa.alt(&[key, open])? };
            }
            if idx > 0 {
                let w = self.nfa.ws(key)?;
                let comma = self.nfa.lit(b",", w)?;
                rest = if is_req { comma } else { self.nfa.alt(&[comma, rest])? };
            }
        }
        let open_ws = self.nfa.ws(open)?;
        self.nfa.lit(b"{", open_ws)
    }

    fn value(&mut self, schema: &'a Value, depth: usize, next: u32) -> Res<u32> {
        if depth > 64 {
            return Err("schema nests too deeply".into());
        }
        let schema = self.resolve(schema, depth)?;
        if schema == &Value::Bool(false) {
            return Err("schema `false` matches no value".into());
        }
        if schema.is_boolean() || schema.as_object().is_some_and(|o| o.is_empty()) {
            return self.any_value(ANY_DEPTH, next);
        }
        if let Some(c) = schema.get("const") {
            return self.nfa.lit(serde_json::to_string(c).map_err(|e| e.to_string())?.as_bytes(), next);
        }
        if let Some(vals) = schema.get("enum").and_then(|v| v.as_array()) {
            let mut alts = Vec::new();
            for v in vals {
                alts.push(
                    self.nfa
                        .lit(serde_json::to_string(v).map_err(|e| e.to_string())?.as_bytes(), next)?,
                );
            }
            return if alts.is_empty() {
                Err("empty enum".into())
            } else {
                self.nfa.alt(&alts)
            };
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(subs) = schema.get(key).and_then(|v| v.as_array()) {
                let mut alts = Vec::new();
                for s in subs {
                    alts.push(self.value(s, depth + 1, next)?);
                }
                return if alts.is_empty() {
                    Err(format!("empty {key}"))
                } else {
                    self.nfa.alt(&alts)
                };
            }
        }
        if let Some(all) = schema.get("allOf") {
            // Pydantic's way to put a description beside a `$ref`.
            return match all.as_array().map(Vec::as_slice) {
                Some([one]) if schema.get("properties").is_none() => self.value(one, depth + 1, next),
                _ => Err("allOf is not supported".into()),
            };
        }
        let nullable = schema.get("nullable").and_then(|v| v.as_bool()).unwrap_or(false);
        let types: Vec<String> = match schema.get("type") {
            Some(Value::String(t)) => vec![t.clone()],
            Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
            _ if schema.get("properties").is_some() => vec!["object".into()],
            _ if schema.get("items").is_some() => vec!["array".into()],
            _ => return self.any_value(ANY_DEPTH, next),
        };
        let mut alts = Vec::new();
        for t in &types {
            alts.push(self.typed(t, schema, depth, next)?);
        }
        if nullable && !types.iter().any(|t| t == "null") {
            alts.push(self.nfa.lit(b"null", next)?);
        }
        if alts.is_empty() {
            return Err("empty type list".into());
        }
        self.nfa.alt(&alts)
    }
}

const DEAD: u32 = u32::MAX;

struct Dfa {
    nfa: Nfa,
    accept: u32,
    sets: Vec<Vec<u32>>,
    index: HashMap<Vec<u32>, u32>,
    /// The last round of `closure` that met a state.
    seen: Vec<u64>,
    round: u64,
    trans: Vec<[u32; 256]>,
    masks: HashMap<u32, Arc<Vec<u64>>>,
    tok_fp: u64,
    /// Fast identity `(data_ptr, data_len, offs_ptr, offs_len)` to avoid re-hashing the vocab on every call.
    tok_fast: (usize, usize, usize, usize),
}

const UNKNOWN: u32 = u32::MAX - 1;
/// Bounds on lazily built DFA data for one (possibly hostile) schema: states cost 1 KiB of transitions each,
/// and every cached vocabulary mask ~31 KiB for a 250k vocabulary.
const MAX_DFA_STATES: usize = 8192;
const MAX_CACHED_MASKS: usize = 256;

impl Dfa {
    fn closure(&mut self, seed: &[u32]) -> Vec<u32> {
        self.round += 1;
        self.seen.resize(self.nfa.edges.len(), 0);
        let mut stack: Vec<u32> = seed.to_vec();
        let mut out = Vec::new();
        while let Some(s) = stack.pop() {
            if std::mem::replace(&mut self.seen[s as usize], self.round) == self.round {
                continue;
            }
            out.push(s);
            stack.extend(self.nfa.eps[s as usize].iter().copied());
        }
        out.sort_unstable();
        out
    }

    fn intern(&mut self, set: Vec<u32>) -> u32 {
        if let Some(&i) = self.index.get(&set) {
            return i;
        }
        let id = self.sets.len() as u32;
        self.index.insert(set.clone(), id);
        self.sets.push(set);
        self.trans.push([UNKNOWN; 256]);
        id
    }

    fn step(&mut self, sid: u32, b: u8) -> u32 {
        if sid == DEAD {
            return DEAD;
        }
        let cached = self.trans[sid as usize][b as usize];
        if cached != UNKNOWN {
            return cached;
        }
        let mut targets = Vec::new();
        for &s in &self.sets[sid as usize] {
            for (set, t) in &self.nfa.edges[s as usize] {
                if set.has(b) {
                    targets.push(*t);
                }
            }
        }
        let next = if targets.is_empty() {
            DEAD
        } else {
            let c = self.closure(&targets);
            if self.sets.len() >= MAX_DFA_STATES && !self.index.contains_key(&c) {
                DEAD // state budget exhausted: reject the path instead of growing without bound
            } else {
                self.intern(c)
            }
        };
        self.trans[sid as usize][b as usize] = next;
        next
    }

    fn is_accepting(&self, sid: u32) -> bool {
        sid != DEAD && self.sets[sid as usize].binary_search(&self.accept).is_ok()
    }

    fn mask(&mut self, sid: u32, tok: &Tokenizer, n: usize) -> Arc<Vec<u64>> {
        // The DFA is shared between models; masks are only valid for the vocabulary they were built with.
        let (data, offs) = tok.token_bytes_table();
        let fast_id = (data.as_ptr() as usize, data.len(), offs.as_ptr() as usize, offs.len());
        if self.tok_fast != fast_id {
            let fp = vocab_fingerprint(tok);
            if self.tok_fp != fp {
                self.masks.clear();
                self.tok_fp = fp;
            }
            self.tok_fast = fast_id;
        }
        if let Some(m) = self.masks.get(&sid) {
            if m.len() == n.div_ceil(64) {
                return Arc::clone(m);
            }
        }
        let mut bits = vec![0u64; n.div_ceil(64)];
        let n_tab = n.min(offs.len().saturating_sub(1));
        // In sorted order, so that what tokens begin with in common is looked at once. `at[d]`: the state after `d` bytes.
        let mut at = vec![sid];
        for &(id, shared) in tok.sorted_vocab() {
            let id = id as usize;
            if id >= n_tab {
                at.truncate(shared as usize + 1);
                continue;
            }
            let bytes = &data[offs[id] as usize..offs[id + 1] as usize];
            at.truncate(shared as usize + 1);
            // Shorter than that: the common beginning is not allowed.
            if at.len() == shared as usize + 1 {
                for &b in &bytes[shared as usize..] {
                    let s = self.step(at[at.len() - 1], b);
                    if s == DEAD {
                        break;
                    }
                    at.push(s);
                }
            }
            if at.len() == bytes.len() + 1 {
                bits[id >> 6] |= 1u64 << (id & 63);
            }
        }
        let complete = self.is_accepting(sid);
        for id in tok.eog_ids() {
            let i = id as usize;
            if i < n {
                if complete {
                    bits[i >> 6] |= 1u64 << (i & 63);
                } else {
                    bits[i >> 6] &= !(1u64 << (i & 63));
                }
            }
        }
        let m = Arc::new(bits);
        if self.masks.len() >= MAX_CACHED_MASKS {
            self.masks.clear();
        }
        self.masks.insert(sid, Arc::clone(&m));
        m
    }
}

/// Cheap identity of a tokenizer's vocabulary (size plus sampled token bytes).
fn vocab_fingerprint(tok: &Tokenizer) -> u64 {
    use std::hash::{Hash, Hasher};
    let (data, offs) = tok.token_bytes_table();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    data.len().hash(&mut h);
    offs.len().hash(&mut h);
    let step = (data.len() / 4096).max(1);
    for b in data.iter().step_by(step) {
        b.hash(&mut h);
    }
    for o in offs.iter().step_by((offs.len() / 1024).max(1)) {
        o.hash(&mut h);
    }
    h.finish()
}

fn cache() -> &'static Mutex<Vec<([u8; 32], Arc<Mutex<Dfa>>)>> {
    static C: OnceLock<Mutex<Vec<([u8; 32], Arc<Mutex<Dfa>>)>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// Grammar state for one generation under a compiled schema (cheap to clone; the DFA and its
/// masks are shared between requests that use the same schema).
#[derive(Clone)]
pub struct SchemaGrammar {
    dfa: Arc<Mutex<Dfa>>,
    state: u32,
}

impl SchemaGrammar {
    /// Compiles `schema` (a JSON Schema object). Errors name the unsupported construct.
    pub fn new(schema: &Value) -> Result<Self, String> {
        // Keyed by a digest: a schema can be megabytes of text (descriptions), and 16 of them stay cached.
        let key: [u8; 32] = {
            use sha2::Digest;
            sha2::Sha256::digest(schema.to_string().as_bytes()).into()
        };
        {
            let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = c.iter().position(|(k, _)| *k == key) {
                let e = c.remove(pos);
                c.insert(0, e);
                let dfa = Arc::clone(&c[0].1);
                let start = 0;
                return Ok(Self { dfa, state: start });
            }
        }
        let mut comp = Compiler {
            nfa: Nfa::default(),
            root: schema,
        };
        let accept = comp.nfa.state()?;
        let end = comp.nfa.ws(accept)?;
        let body = comp.value(schema, 0, end)?;
        let start_ws = comp.nfa.ws(body)?;
        let mut dfa = Dfa {
            nfa: comp.nfa,
            accept,
            sets: Vec::new(),
            index: HashMap::new(),
            seen: Vec::new(),
            round: 0,
            trans: Vec::new(),
            masks: HashMap::new(),
            tok_fp: 0,
            tok_fast: (0, 0, 0, 0),
        };
        let c0 = dfa.closure(&[start_ws]);
        let s0 = dfa.intern(c0);
        debug_assert_eq!(s0, 0);
        let dfa = Arc::new(Mutex::new(dfa));
        let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
        c.insert(0, (key, Arc::clone(&dfa)));
        c.truncate(16);
        Ok(Self { dfa, state: 0 })
    }

    pub fn is_complete(&self) -> bool {
        self.dfa.lock().unwrap_or_else(|e| e.into_inner()).is_accepting(self.state)
    }

    pub fn feed_byte(&mut self, b: u8) -> bool {
        let mut d = self.dfa.lock().unwrap_or_else(|e| e.into_inner());
        let next = d.step(self.state, b);
        if next == DEAD {
            false
        } else {
            self.state = next;
            true
        }
    }

    /// Whether the mask of this state is there already.
    pub fn mask_is_ready(&self) -> bool {
        let d = self.dfa.lock().unwrap_or_else(|e| e.into_inner());
        d.masks.contains_key(&self.state)
    }

    /// Whether the next token may be `id`.
    pub fn allows(&self, tok: &Tokenizer, id: u32) -> bool {
        let mut d = self.dfa.lock().unwrap_or_else(|e| e.into_inner());
        if tok.is_eog(id) {
            return d.is_accepting(self.state);
        }
        let bytes = tok.token_bytes_ref(id);
        let end = bytes.iter().try_fold(self.state, |s, &b| Some(d.step(s, b)).filter(|&s| s != DEAD));
        !bytes.is_empty() && end.is_some()
    }

    pub fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        let n = logits.len();
        let bits = self.dfa.lock().unwrap_or_else(|e| e.into_inner()).mask(self.state, tok, n);
        for (wi, &word) in bits.iter().enumerate() {
            let base = wi << 6;
            if word == u64::MAX {
                continue;
            }
            let end = (base + 64).min(n);
            if base >= end {
                break;
            }
            if word == 0 {
                logits[base..end].fill(f32::NEG_INFINITY);
                continue;
            }
            let mut inv = !word;
            while inv != 0 {
                let idx = base + inv.trailing_zeros() as usize;
                if idx >= end {
                    break;
                }
                logits[idx] = f32::NEG_INFINITY;
                inv &= inv - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SchemaGrammar;
    use serde_json::json;

    fn accepts(schema: serde_json::Value, doc: &str) -> bool {
        let mut g = SchemaGrammar::new(&schema).unwrap();
        doc.bytes().all(|b| g.feed_byte(b)) && g.is_complete()
    }

    #[test]
    fn many_properties_do_not_overflow_the_stack() {
        let schema = |n: usize| {
            let props: serde_json::Map<_, _> = (0..n).map(|i| (format!("p{i}"), json!({ "type": "null" }))).collect();
            json!({ "type": "object", "properties": props, "required": ["p3"] })
        };
        let small = std::thread::Builder::new().stack_size(256 << 10);
        let run = small.spawn(move || {
            assert!(SchemaGrammar::new(&schema(100_000)).is_err());
            assert!(accepts(schema(2000), r#"{"p1": null, "p3": null, "p1999": null}"#));
            assert!(accepts(schema(2000), r#"{"p3":null}"#));
            assert!(!accepts(schema(2000), r#"{"p1": null, "p4": null}"#), "p3 is required");
            assert!(!accepts(schema(2000), r#"{"p3": null "p4": null}"#), "no comma");
            assert!(!accepts(schema(2000), r#"{, "p3": null}"#));
        });
        run.unwrap().join().unwrap();
    }

    #[test]
    fn object_with_required_and_optional_properties() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "age": { "type": "integer" },
                "tags": { "type": "array", "items": { "type": "string" } },
                "nick": { "type": ["string", "null"] }
            },
            "required": ["name", "age"]
        });
        assert!(accepts(schema.clone(), r#"{"name": "Ada", "age": 36}"#));
        assert!(accepts(schema.clone(), r#"{"name":"Ada","age":-3,"tags":["a","b"],"nick":null}"#));
        assert!(accepts(
            schema.clone(),
            "{\n  \"name\": \"Ada\",\n  \"age\": 36,\n  \"nick\": \"A\"\n}"
        ));
        assert!(!accepts(schema.clone(), r#"{"name": "Ada"}"#), "missing required age");
        assert!(!accepts(schema.clone(), r#"{"name": "Ada", "age": 3.5}"#), "age is an integer");
        assert!(
            !accepts(schema.clone(), r#"{"age": 36, "name": "Ada"}"#),
            "properties keep declared order"
        );
        assert!(
            !accepts(schema.clone(), r#"{"name": "Ada", "age": 36, "extra": 1}"#),
            "undeclared property"
        );
        assert!(!accepts(schema, r#"{"name": 5, "age": 36}"#));
    }

    #[test]
    fn enums_consts_any_of_arrays_and_refs() {
        let schema = json!({
            "type": "object",
            "properties": {
                "kind": { "enum": ["a", "bb", 3, null] },
                "v": { "anyOf": [ { "type": "boolean" }, { "$ref": "#/$defs/pt" } ] },
                "list": { "type": "array", "items": { "type": "number" }, "minItems": 1, "maxItems": 2 },
                "fixed": { "const": "x" }
            },
            "required": ["kind", "v", "list", "fixed"],
            "$defs": { "pt": { "type": "object", "properties": { "x": { "type": "number" } }, "required": ["x"] } }
        });
        assert!(accepts(schema.clone(), r#"{"kind": "bb", "v": true, "list": [1.5], "fixed": "x"}"#));
        assert!(accepts(
            schema.clone(),
            r#"{"kind": 3, "v": {"x": -2e3}, "list": [1, 2], "fixed": "x"}"#
        ));
        assert!(!accepts(schema.clone(), r#"{"kind": "c", "v": true, "list": [1], "fixed": "x"}"#));
        assert!(
            !accepts(schema.clone(), r#"{"kind": "a", "v": true, "list": [], "fixed": "x"}"#),
            "minItems 1"
        );
        assert!(
            !accepts(schema.clone(), r#"{"kind": "a", "v": true, "list": [1,2,3], "fixed": "x"}"#),
            "maxItems 2"
        );
        assert!(!accepts(schema, r#"{"kind": "a", "v": true, "list": [1], "fixed": "y"}"#));
    }

    #[test]
    fn max_items_without_min_items_is_exact() {
        for max in 1..=3u32 {
            let schema = json!({ "type": "array", "items": { "type": "integer" }, "maxItems": max });
            let ok = |n: u32| {
                let body = (0..n).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
                accepts(schema.clone(), &format!("[{body}]"))
            };
            assert!(ok(0) && ok(max), "maxItems {max}");
            assert!(!ok(max + 1), "maxItems {max} accepted {} items", max + 1);
        }
    }

    #[test]
    fn free_form_objects_and_top_level_scalars() {
        assert!(accepts(json!({ "type": "object" }), r#"{"a": [1, {"b": null}], "c": "d"}"#));
        assert!(!accepts(json!({ "type": "object" }), "[1]"));
        assert!(accepts(json!({ "type": "array", "items": { "type": "integer" } }), "[1, 2, 3]"));
        assert!(accepts(json!({ "type": "string" }), "\"caf\u{e9} \\u00e9 \\n\""));
        assert!(!accepts(json!({ "type": "string" }), "\"unterminated"));
    }

    #[test]
    fn maps_of_recursive_schemas_take_any_values() {
        let map = json!({ "type": "object", "additionalProperties": { "$ref": "#" } });
        assert!(accepts(map.clone(), r#"{"a": {"b": {}}, "c": {}}"#));
        assert!(!accepts(map, "[1]"));
        // Pydantic's `dict[str, Node]` inside of `Node`.
        let node = json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "kids": { "type": "object", "additionalProperties": { "$ref": "#/$defs/Node" } }
            },
            "required": ["name"]
        });
        let tree = json!({ "$ref": "#/$defs/Node", "$defs": { "Node": node } });
        assert!(accepts(tree.clone(), r#"{"name": "r", "kids": {"a": {"name": "x", "kids": {}}}}"#));
        assert!(!accepts(tree.clone(), r#"{"name": 1}"#), "the rest of the schema still holds");
        assert!(!accepts(tree, r#"{"name": "r", "kids": [1]}"#));
        // `dict[str, Tree]`, with a `list[Tree]` inside of `Tree`: the map is not part of the loop.
        let trees = json!({
            "type": "object",
            "properties": {
                "n": { "type": "integer" },
                "trees": { "type": "object", "additionalProperties": { "$ref": "#/$defs/Tree" } }
            },
            "$defs": { "Tree": { "type": "object", "properties": {
                "subs": { "type": "array", "items": { "$ref": "#/$defs/Tree" } } } } }
        });
        assert!(accepts(trees.clone(), r#"{"n": 1, "trees": {"a": {"subs": []}, "b": 2}}"#));
        assert!(!accepts(trees, r#"{"n": "x", "trees": {}}"#));
        // One schema used twice is no loop: the values are checked.
        let leaves = json!({
            "type": "object",
            "additionalProperties": { "type": "object", "properties": {
                "a": { "$ref": "#/$defs/Leaf" }, "b": { "$ref": "#/$defs/Leaf" } } },
            "$defs": { "Leaf": { "type": "integer" } }
        });
        assert!(accepts(leaves.clone(), r#"{"k": {"a": 1, "b": 2}}"#));
        assert!(!accepts(leaves, r#"{"k": {"a": 1, "b": "x"}}"#));
        // Other errors stay, and so does the one for a recursive schema outside of a map.
        let error = |schema: serde_json::Value| SchemaGrammar::new(&schema).err().unwrap();
        let e = error(json!({ "type": "object", "properties": {
            "x": { "type": "widget" }, "kids": { "type": "object", "additionalProperties": { "$ref": "#" } } } }));
        assert!(e.contains("widget"), "{e}");
        let e = error(json!({ "type": "object", "properties": { "next": { "$ref": "#" } } }));
        assert!(e.contains("nests too deeply"), "{e}");
        let e = error(json!({ "type": "array", "items": { "$ref": "#" } }));
        assert!(e.contains("nests too deeply"), "{e}");
    }

    #[test]
    fn unsupported_constructs_name_themselves() {
        let e = SchemaGrammar::new(&json!({ "allOf": [ { "type": "string" }, { "minLength": 1 } ] }))
            .err()
            .unwrap();
        assert!(e.contains("allOf"), "{e}");
        let e = SchemaGrammar::new(&json!({ "type": "widget" })).err().unwrap();
        assert!(e.contains("widget"), "{e}");
    }

    #[test]
    fn whitespace_between_tokens_is_limited() {
        let schema = json!({ "type": "object", "properties": { "a": { "type": "string" } }, "required": ["a"] });
        let mut g = SchemaGrammar::new(&schema).unwrap();
        assert_eq!((0..1000).take_while(|_| g.feed_byte(b'\n')).count(), super::WS_MAX);
        assert!(g.feed_byte(b'{'), "the document can still start");
        let long = " ".repeat(1000);
        assert!(accepts(schema.clone(), &format!("{{\"a\": \"{long}\"}}")));
        assert!(!accepts(schema, &format!("{{\"a\":{long}\"\"}}")));
    }
}
