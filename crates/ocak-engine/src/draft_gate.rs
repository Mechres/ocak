//! Decides when drafting with a model (DFlash, or a model's own draft heads) is worth its time.

/// Whether to draft the next step. Drafting costs a drafter pass and a verify of many rows, which is slow when either runs
/// from host memory: on Muse Glimmer 30B at 12 GB code goes at 27 tok/s with drafts and 11.5 without, prose at 7 and 12.
/// So both ways are timed, and the slower one is only tried again now and then, ever more rarely while it stays slower.
#[derive(Debug, Default)]
pub(crate) struct DraftGate {
    /// Without the drafter (plain steps and prompt lookup).
    plain: Pace,
    /// With it, since drafting resumed.
    drafted: Pace,
    /// Drafted steps since drafting resumed.
    steps: u32,
    /// Tokens to do without the drafter before trying it again.
    plain_left: u32,
    /// `plain_left` for the next time drafting turns out slower.
    pause: u32,
}

/// Seconds and tokens of recent steps, older ones counting less.
#[derive(Debug, Default)]
struct Pace {
    secs: f64,
    tokens: f64,
}

impl Pace {
    fn add(&mut self, secs: f64, tokens: usize, keep: f64) {
        self.secs = keep * self.secs + secs;
        self.tokens = keep * self.tokens + tokens as f64;
    }

    fn per_token(&self) -> f64 {
        self.secs / self.tokens
    }
}

impl DraftGate {
    const MIN_PAUSE: u32 = 12;
    const MAX_PAUSE: u32 = 96;

    pub fn draft_now(&self) -> bool {
        self.plain_left == 0
    }

    /// A new answer: drafting gets a fresh chance, after a few plain steps if those were never timed.
    pub fn new_turn(&mut self) {
        self.plain_left = if self.plain.tokens == 0.0 { 3 } else { 0 };
        self.pause = Self::MIN_PAUSE;
        self.resume();
    }

    fn resume(&mut self) {
        (self.drafted, self.steps) = (Pace::default(), 0);
    }

    /// A step without the drafter that produced `tokens`.
    pub fn plain_step(&mut self, mut secs: f64, tokens: usize) {
        if self.plain.tokens > 0.0 {
            // A single slow step (another program, a page fault) should not count for much.
            secs = secs.min(4.0 * self.plain.per_token() * tokens as f64);
        }
        self.plain.add(secs, tokens, 0.9);
        if self.plain_left > 0 {
            self.plain_left = self.plain_left.saturating_sub(tokens as u32);
            if self.plain_left == 0 {
                self.resume();
            }
        }
    }

    /// A drafted step that produced `tokens` (at least one).
    pub fn drafted_step(&mut self, secs: f64, tokens: usize) {
        self.drafted.add(secs, tokens, 0.8);
        self.steps += 1;
        if self.plain.tokens == 0.0 {
            return;
        }
        let ratio = self.drafted.per_token() / self.plain.per_token();
        // Two steps show a clear loss, more are needed for a close one.
        if (self.steps >= 2 && ratio > 2.0) || (self.steps >= 3 && ratio > 1.3) || (self.steps >= 8 && ratio > 1.1) {
            // Where one try costs as much as many plain steps (fast plain steps, a long context), tries are rarer, from
            // the first one on.
            let lost = (self.drafted.secs / self.plain.per_token() - self.drafted.tokens).max(0.0);
            self.pause = self.pause.max((8.0 * (lost - 4.0)) as u32);
            self.plain_left = self.pause;
            self.pause = (self.pause * 2).min(Self::MAX_PAUSE.max((16.0 * lost) as u32));
        } else if self.steps >= 12 {
            self.pause = Self::MIN_PAUSE;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DraftGate;

    /// Seconds for `n` tokens of text whose drafted steps give `per_step(token index)` tokens, with the step times of Muse
    /// Glimmer 30B on a 12 GB card (plain 85 ms, drafted 220 ms).
    fn run(g: &mut DraftGate, n: usize, per_step: impl Fn(usize) -> usize) -> f64 {
        let (mut done, mut t) = (0, 0.0);
        g.new_turn();
        while done < n {
            let (secs, k) = if g.draft_now() { (0.220, per_step(done)) } else { (0.085, 1) };
            if g.draft_now() {
                g.drafted_step(secs, k);
            } else {
                g.plain_step(secs, k);
            }
            done += k;
            t += secs;
        }
        t
    }

    #[test]
    fn picks_the_faster_way() {
        let mut g = DraftGate::default();
        let (plain, code) = (400.0 * 0.085, 400.0 / 7.0 * 0.220);
        // Code from the start, and prose from the start: close to the better way in both.
        assert!(run(&mut g, 400, |_| 7) < 1.08 * code);
        assert!(run(&mut g, 400, |_| 1) < 1.15 * plain);
        // Prose that turns into code, and back.
        let mixed = 200.0 * 0.085 + 200.0 / 7.0 * 0.220;
        assert!(run(&mut g, 400, |i| if i < 200 { 1 } else { 7 }) < 1.4 * mixed);
        assert!(run(&mut g, 400, |i| if i < 200 { 7 } else { 1 }) < 1.2 * mixed);
    }

    #[test]
    fn expensive_tries_are_rare() {
        // A 58K-token context on an RX 6900 XT: plain 32 ms, drafted 550 ms with little accepted.
        let mut g = DraftGate::default();
        g.new_turn();
        let (mut done, mut t) = (0, 0.0);
        while done < 600 {
            let (secs, k) = if g.draft_now() { (0.550, 2) } else { (0.032, 1) };
            if g.draft_now() {
                g.drafted_step(secs, k);
            } else {
                g.plain_step(secs, k);
            }
            done += k;
            t += secs;
        }
        assert!(t < 1.2 * 600.0 * 0.032, "{t}");
    }
}
