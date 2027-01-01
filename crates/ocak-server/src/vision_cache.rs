//! Recent encoder outputs (pictures, audio clips, videos) by content, so a chat that sends its pictures again with every
//! turn encodes each of them once.
use ocak_engine::vision::VisionEmbeds;
use std::sync::Arc;

/// Memory for cached outputs. A screenshot at 512 tokens is 5 to 10 MB.
const MAX_BYTES: usize = 256 << 20;
/// This many stay whatever their size (a long video alone can be over the limit).
const MIN_ENTRIES: usize = 4;

/// Least recently used first.
#[derive(Default)]
pub(crate) struct VisionCache {
    entries: Vec<(String, Arc<VisionEmbeds>)>,
}

fn bytes(e: &VisionEmbeds) -> usize {
    e.main
        .iter()
        .chain(e.deepstack.iter().flatten())
        .map(|row| std::mem::size_of_val(row.as_slice()))
        .sum()
}

impl VisionCache {
    pub(crate) fn get(&self, key: &str) -> Option<Arc<VisionEmbeds>> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, e)| Arc::clone(e))
    }

    /// Makes the media of one request, in prompt order, the most recently used and drops old ones over the limit.
    pub(crate) fn keep(&mut self, used: impl IntoIterator<Item = (String, Arc<VisionEmbeds>)>) {
        self.keep_within(used, MAX_BYTES);
    }

    fn keep_within(&mut self, used: impl IntoIterator<Item = (String, Arc<VisionEmbeds>)>, max_bytes: usize) {
        for (key, e) in used {
            self.entries.retain(|(k, _)| *k != key);
            self.entries.push((key, e));
        }
        let mut total: usize = self.entries.iter().map(|(_, e)| bytes(e)).sum();
        while total > max_bytes && self.entries.len() > MIN_ENTRIES {
            total -= bytes(&self.entries.remove(0).1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 400 bytes.
    fn media(names: &[&str]) -> Vec<(String, Arc<VisionEmbeds>)> {
        let e = || Arc::new(VisionEmbeds::new((1, 1), vec![vec![0.0; 50]], vec![vec![vec![0.0; 50]]]));
        names.iter().map(|n| (n.to_string(), e())).collect()
    }

    fn names(c: &VisionCache) -> String {
        c.entries.iter().map(|(k, _)| k.as_str()).collect()
    }

    #[test]
    fn a_chat_with_eight_pictures_finds_all_of_them() {
        let mut c = VisionCache::default();
        c.keep(media(&["a", "b", "c", "d", "e", "f", "g", "h"]));
        assert!("abcdefgh".chars().all(|k| c.get(&k.to_string()).is_some()));
        assert!(c.get("i").is_none());
    }

    #[test]
    fn the_least_recently_used_goes_first() {
        let mut c = VisionCache::default();
        c.keep_within(media(&["a", "b", "c", "d", "e"]), 2000);
        // "a" was only found, not encoded again: it still counts as used.
        c.keep_within(media(&["a", "f"]), 2000);
        assert_eq!(names(&c), "cdeaf");
    }

    #[test]
    fn four_stay_whatever_their_size() {
        let mut c = VisionCache::default();
        c.keep_within(media(&["a", "b", "c", "d", "e"]), 100);
        assert_eq!(names(&c), "bcde");
    }
}
