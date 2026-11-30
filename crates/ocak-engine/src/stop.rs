//! Stop-sequence filtering for streamed generation.
//!
//! Stop strings can end in the middle of a token and span several tokens, and they must not be
//! part of the returned (or streamed) text. `StopFilter` sits between the detokenizer and the
//! output: it releases text as soon as it can no longer be the start of a stop string, holds back
//! a suffix that still could be, and cuts the output right before the first stop occurrence.

#[derive(Debug, Default)]
pub struct StopFilter {
    stops: Vec<String>,
    /// Detokenized text not yet released (always a possible start of a stop string).
    pending: String,
    stopped: bool,
    matched: Option<String>,
}

impl StopFilter {
    pub fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            pending: String::new(),
            stopped: false,
            matched: None,
        }
    }

    /// Feeds newly detokenized text. Returns the text that may be output now and whether a stop
    /// sequence was found (the returned text then ends right before it; nothing more follows).
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.pending.push_str(piece);
        // Earliest stop occurrence anywhere in the pending text.
        if let Some((cut, i)) = self
            .stops
            .iter()
            .enumerate()
            .filter_map(|(i, s)| self.pending.find(s.as_str()).map(|c| (c, i)))
            .min()
        {
            self.stopped = true;
            self.matched = Some(self.stops[i].clone());
            let out = self.pending[..cut].to_string();
            self.pending.clear();
            return (out, true);
        }
        // Hold back the longest suffix that is a proper prefix of some stop string.
        let p = self.pending.as_bytes();
        let mut keep = 0usize;
        for s in &self.stops {
            let s = s.as_bytes();
            for k in (keep + 1..s.len().min(p.len() + 1)).rev() {
                if p[p.len() - k..] == s[..k] {
                    keep = k;
                    break;
                }
            }
        }
        let split = p.len() - keep;
        debug_assert!(self.pending.is_char_boundary(split));
        let out = self.pending[..split].to_string();
        self.pending.drain(..split);
        (out, false)
    }

    /// End of generation without a stop: releases the held-back text.
    pub fn flush(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// The stop sequence that ended generation, if any.
    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::StopFilter;

    fn run(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut f = StopFilter::new(&stops);
        let mut out = String::new();
        for p in pieces {
            let (o, stop) = f.push(p);
            out.push_str(&o);
            if stop {
                return (out, true);
            }
        }
        out.push_str(&f.flush());
        (out, false)
    }

    #[test]
    fn stop_inside_a_token_is_found_and_cut() {
        assert_eq!(run(&["```"], &["code", "```\n", "more"]), ("code".into(), true));
    }

    #[test]
    fn stop_spanning_tokens_is_not_leaked() {
        let stops = vec!["\nUser:".to_string()];
        let mut f = StopFilter::new(&stops);
        assert_eq!(f.push("Hi"), ("Hi".into(), false));
        assert_eq!(f.push("\nUs"), ("".into(), false)); // held back: could start the stop
        assert_eq!(f.push("er: x"), ("".into(), true));
        assert_eq!(f.matched(), Some("\nUser:"));
    }

    #[test]
    fn held_back_text_is_released_when_it_diverges_or_at_the_end() {
        assert_eq!(run(&["\nUser:"], &["a\nU", "nder"]), ("a\nUnder".into(), false));
        assert_eq!(run(&["END"], &["the E"]), ("the E".into(), false));
    }

    #[test]
    fn earliest_of_several_stops_wins_and_unicode_is_safe() {
        assert_eq!(run(&["b", "çö"], &["aaçöxb"]), ("aa".into(), true));
        assert_eq!(run(&["öx"], &["ğö", "y"]), ("ğöy".into(), false));
    }

    #[test]
    fn no_stops_passes_through() {
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
    }
}
