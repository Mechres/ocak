use super::*;

#[test]
fn moe_prefill_batch_fits_vram_and_ring() {
    let row = 300 << 10; // Qwen3-30B-A3B: about 300 KB per token
    assert_eq!(moe_prefill_batch(4 << 30, row, None), 2048);
    assert_eq!(moe_prefill_batch(800 << 20, row, None), 1024);
    assert_eq!(moe_prefill_batch(100 << 20, row, None), PREFILL_BATCH_TIGHT);
    // A batch must never exceed what the sliding-window ring absorbs, however much VRAM is free.
    assert_eq!(moe_prefill_batch(u64::MAX, row, Some(512)), 512);
    const { assert!(PREFILL_BATCH <= crate::swa_pool::SWA_CHUNK) };
}
