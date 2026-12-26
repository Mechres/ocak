// Integer unpacking for the int8-dot matmul (qmm_q8.comp).
// dqi8(rb, k0, q0, q1, d, m): the 8 weights at columns k0..k0+8 (k0 % 8 == 0) of the row at
// byte offset rb are d * q[i] - m, with q[i] signed int8 packed little-endian into q0 (i < 4)
// and q1 (i >= 4). d and m are constant over the 16-column group containing k0.
// The including shader defines `w` (uint8_t[]), `w32` (uint[], same buffer) and `tbl` (IQ
// grid tables).
// fp16 at an even byte offset: one aligned 32-bit load.
// Lookup-table word i (IQ grids / signs / IQ4 values); an including shader may redirect it to
// a shared-memory copy of the range its format uses.
#ifndef TBL
#define TBL(i) tbl[i]
#endif
float f16at(uint o) { return unpackHalf2x16(w32[o >> 2] >> ((o & 2u) << 3)).x; }
uint pack4(int a, int b, int c, int e) {
    return uint(a & 0xFF) | (uint(b & 0xFF) << 8) | (uint(c & 0xFF) << 16) | (uint(e & 0xFF) << 24);
}
// 4 bytes at any offset from two aligned 32-bit loads (funnel shift; sh = 0 adds nothing since
// (x << 1) << 31 drops every bit of x << 1).
uint bytes4(uint o) {
    uint a = o >> 2;
    uint sh = (o & 3u) << 3;
    return (w32[a] >> sh) | ((w32[a + 1u] << 1) << (31u - sh));
}
// Apply 4 sign bits (bit j -> byte j) to packed unsigned bytes g, all nonzero and < 0x80:
// bytes with the bit set become 256 - g (two's complement), with no carry between bytes.
uint apply_signs4(uint g, uint bits) {
    uint m = ((bits & 0xFu) * 0x00204081u) & 0x01010101u;   // bit j -> bit 0 of byte j
    return (g ^ ((m << 8) - m)) + m;                         // (m << 8) - m == m * 0xFF
}
#ifdef SMASK_LO
// Negate the bytes of g where M has 0xFF (M from the shared sign-mask table smask).
uint neg_bytes(uint g, uint m) { return (g ^ m) + ((m >> 7) & 0x01010101u); }
#define SIGNED2(lo, hi, si, qa, qb) qa = neg_bytes(lo, smask[2u * (si)]); qb = neg_bytes(hi, smask[2u * (si) + 1u]);
#endif
// 16 bits at an even byte offset with one aligned 32-bit load (single-byte loads are separate
// memory instructions: merging adjacent scale bytes made Q3_K 30% faster).
uint u16at(uint o) { return (w32[o >> 2] >> ((o & 2u) << 3)) & 0xFFFFu; }
// Per-byte (b - c) for packed bytes with b in [0, 127], c <= 0x7F: no cross-byte borrows.
uint sub_bytes(uint x, uint c) { return ((x | 0x80808080u) - c) ^ 0x80808080u; }

#ifdef Q2_0
// The four 2-bit fields of byte b as bytes, minus 1 (weights -1, 0, 1, 2).
uint q2_4(uint b) {
    uint t = (b | (b << 12)) & 0x000F000Fu;
    return sub_bytes((t | (t << 6)) & 0x03030303u, 0x01010101u);
}
#endif
#ifdef PTQ1_0
uint ptq_step4(inout uint lo, inout uint hi) {
    uint tl = lo + (lo << 1);
    uint th = hi + (hi << 1);
    lo = tl & 0x00FF00FFu;
    hi = th & 0x00FF00FFu;
    uint r = ((tl >> 8) & 0x00030003u) | (th & 0x03000300u);
    return sub_bytes(r, 0x01010101u);
}
uint ptq_trit4(uint lo, uint hi) {
    uint tl = lo + (lo << 1);
    uint th = hi + (hi << 1);
    uint r = ((tl >> 8) & 0x00030003u) | (th & 0x03000300u);
    return sub_bytes(r, 0x01010101u);
}
uint ptq_pow3(uint x, uint n) {
    if (n == 1u) return (x + (x << 1)) & 0x00FF00FFu;
    if (n == 2u) return (x + (x << 3)) & 0x00FF00FFu;
    if (n == 3u) {
        uint t = x + (x << 3);
        return (t + (t << 1)) & 0x00FF00FFu;
    }
    if (n == 4u) return (x + (x << 4) + (x << 6)) & 0x00FF00FFu;
    return x;
}
void ptq_qh(uint tail, out uint q0, out uint q1) {
    uint h = (tail & 0xFFu) | ((tail & 0xFF00u) << 8);
    uint t0 = h + (h << 1); h = t0 & 0x00FF00FFu;
    uint t1 = h + (h << 1); h = t1 & 0x00FF00FFu;
    uint t2 = h + (h << 1); h = t2 & 0x00FF00FFu;
    uint t3 = h + (h << 1);
    q0 = sub_bytes(((t0 >> 8) & 3u) | ((t0 >> 16) & 0x300u) | ((t1 << 8) & 0x00030000u) | (t1 & 0x03000000u), 0x01010101u);
    q1 = sub_bytes(((t2 >> 8) & 3u) | ((t2 >> 16) & 0x300u) | ((t3 << 8) & 0x00030000u) | (t3 & 0x03000000u), 0x01010101u);
}
#endif

void dqi8(uint rb, uint k0, out uint q0, out uint q1, out float d, out float m) {
#if defined(Q4_K) || defined(Q5_K)
#if defined(Q4_K)
    uint b = rb + (k0 >> 8) * 144u;
#else
    uint b = rb + (k0 >> 8) * 176u;
#endif
    uint j = (k0 >> 5) & 7u;
    uint l = k0 & 31u;
    uint sc, mn;
    // 144- and 176-byte blocks are 4-byte aligned: d/dmin and the 12 packed scale bytes are four word loads.
    uint wb = b >> 2;
    uint dm = w32[wb];
    uint s03 = w32[wb + 1u];   // scales of sub-blocks 0..3
    uint s47 = w32[wb + 2u];   // mins of sub-blocks 0..3
    uint s811 = w32[wb + 3u];  // low nibbles: scales / mins of sub-blocks 4..7
    if (j < 4u) {
        sc = (s03 >> (j * 8u)) & 63u;
        mn = (s47 >> (j * 8u)) & 63u;
    } else {
        uint jj = (j - 4u) * 8u;
        uint lo = (s811 >> jj) & 0xFFu;
        sc = (lo & 0xFu) | (((s03 >> jj) >> 6) & 3u) << 4;
        mn = (lo >> 4) | (((s47 >> jj) >> 6) & 3u) << 4;
    }
    vec2 dmv = unpackHalf2x16(dm);
    d = dmv.x * float(sc);
    m = dmv.y * float(mn);
    uint sh = (j & 1u) * 4u;
#if defined(Q4_K)
    uint qo = (b + 16u + (j >> 1) * 32u + l) >> 2;   // 4-byte aligned: 144-byte blocks
    q0 = (w32[qo] >> sh) & 0x0F0F0F0Fu;
    q1 = (w32[qo + 1u] >> sh) & 0x0F0F0F0Fu;
#else
    uint qo = (b + 48u + (j >> 1) * 32u + l) >> 2;   // 176-byte blocks
    uint ho = (b + 16u + l) >> 2;
    q0 = ((w32[qo] >> sh) & 0x0F0F0F0Fu) | (((w32[ho] >> j) & 0x01010101u) << 4);
    q1 = ((w32[qo + 1u] >> sh) & 0x0F0F0F0Fu) | (((w32[ho + 1u] >> j) & 0x01010101u) << 4);
#endif
#elif defined(Q6_K)
    uint b = rb + (k0 >> 8) * 210u;
    uint n = k0 & 255u;
    uint half_ = n >> 7;
    uint g = (n >> 5) & 3u;
    uint l = n & 31u;
    uint qlo = b + half_ * 64u + (g & 1u) * 32u + l;
    uint qho = b + 128u + half_ * 32u + l;
    uint sl = (g >> 1) * 4u;
    uint sh = g * 2u;
    d = f16at(b + 208u) * float(int8_t(w[b + 192u + half_ * 8u + (l >> 4) + 2u * g]));
    m = 0.0;
    // 210-byte blocks are only 2-byte aligned: assemble words from bytes.
    uint lo0 = bytes4(qlo), lo1 = bytes4(qlo + 4u);
    uint hi0 = bytes4(qho), hi1 = bytes4(qho + 4u);
    uint u0 = ((lo0 >> sl) & 0x0F0F0F0Fu) | (((hi0 >> sh) & 0x03030303u) << 4);
    uint u1 = ((lo1 >> sl) & 0x0F0F0F0Fu) | (((hi1 >> sh) & 0x03030303u) << 4);
    // q - 32 per byte without cross-byte borrows: bytes are 0..63, so (b + 0x80) - 0x20
    // stays in 0x60..0x9F, and flipping bit 7 back gives (b - 32) mod 256.
    q0 = sub_bytes(u0, 0x20202020u);
    q1 = sub_bytes(u1, 0x20202020u);
#elif defined(Q5_1)
    // 24-byte 4-byte-aligned Q5_1 blocks: f16 d, f16 m (w = d * q + m), 32-bit qh, 16 nibble bytes.
    uint l = k0 & 31u;
    uint wb = (rb + (k0 >> 5) * 24u) >> 2;
    vec2 dm2 = unpackHalf2x16(w32[wb]);
    d = dm2.x;
    m = -dm2.y;
    uint qh = w32[wb + 1u];
    uint qo = wb + 2u + ((l & 15u) >> 2);
    uint sh = (l >> 4) << 2;
    uint u0 = (w32[qo] >> sh) & 0x0F0F0F0Fu;
    uint u1 = (w32[qo + 1u] >> sh) & 0x0F0F0F0Fu;
    uint hb = (qh >> l) & 0xFFu;
    q0 = u0 | ((((hb & 0xFu) * 0x00204081u) & 0x01010101u) << 4);
    q1 = u1 | ((((hb >> 4) * 0x00204081u) & 0x01010101u) << 4);
#elif defined(Q5_0) || defined(Q4_0)
    // 22-byte (Q5_0: f16 d, 32 high bits, 16 nibble bytes) / 18-byte (Q4_0) blocks: weight l of
    // the block is the low (l < 16) or high nibble of byte l % 16, plus 16 * bit l of qh, minus 16
    // (Q4_0: minus 8). Blocks stay 2-byte aligned, so d and qh are aligned 16-bit loads.
    uint l = k0 & 31u;
#ifdef Q5_0
    uint b = rb + (k0 >> 5) * 22u;
    uint qo = b + 6u + (l & 15u);
#else
    uint b = rb + (k0 >> 5) * 18u;
    uint qo = b + 2u + (l & 15u);
#endif
    uint sh = (l >> 4) << 2;
    d = f16at(b);
    m = 0.0;
    uint u0 = (bytes4(qo) >> sh) & 0x0F0F0F0Fu;
    uint u1 = (bytes4(qo + 4u) >> sh) & 0x0F0F0F0Fu;
#ifdef Q5_0
    uint hb = ((u16at(b + 2u) | (u16at(b + 4u) << 16)) >> l) & 0xFFu;
    u0 |= (((hb & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
    u1 |= (((hb >> 4) * 0x00204081u) & 0x01010101u) << 4;
    q0 = sub_bytes(u0, 0x10101010u);
    q1 = sub_bytes(u1, 0x10101010u);
#else
    q0 = sub_bytes(u0, 0x08080808u);
    q1 = sub_bytes(u1, 0x08080808u);
#endif
#elif defined(Q8_0)
    uint b = rb + (k0 >> 5) * 34u;
    uint o = b + 2u + (k0 & 31u);
    d = f16at(b);
    m = 0.0;
    q0 = bytes4(o);
    q1 = bytes4(o + 4u);
#elif defined(Q2_K)
    uint b = rb + (k0 >> 8) * 84u;
    uint n = k0 & 255u;
    uint half_ = n >> 7;
    uint g = (n >> 5) & 3u;
    uint l = n & 31u;
    uint sc = uint(w[b + half_ * 8u + 2u * g + (l >> 4)]);
    // The 4-bit sub-scale is folded into the integer weights (q * sc <= 45 per byte, so the
    // packed multiply never carries), leaving the superblock d as the only weight scale; the
    // min (per 16) stays separate.
    d = f16at(b + 80u);
    m = f16at(b + 82u) * float(sc >> 4);
    uint qo = (b + 16u + half_ * 32u + l) >> 2;   // 84-byte blocks: 4-byte aligned
    q0 = ((w32[qo] >> (2u * g)) & 0x03030303u) * (sc & 0xFu);
    q1 = ((w32[qo + 1u] >> (2u * g)) & 0x03030303u) * (sc & 0xFu);
#elif defined(Q3_K)
    uint b = rb + (k0 >> 8) * 110u;
    uint n = k0 & 255u;
    uint half_ = n >> 7;
    uint g = (n >> 5) & 3u;
    uint l = n & 31u;
    uint is = half_ * 8u + 2u * g + (l >> 4);
    // 110-byte blocks are 2-byte aligned: read scales + f16 d via word-backed loads instead of byte loads.
    uint lo_pair = u16at(b + 96u + ((is & 7u) & ~1u));
    uint lo_byte = (lo_pair >> (((is & 1u) << 3))) & 0xFFu;
    uint lo4 = (is < 8u) ? (lo_byte & 0xFu) : (lo_byte >> 4);
    uint hi_w = bytes4(b + 104u);
    uint hi2 = (hi_w >> ((is & 3u) * 8u + 2u * (is >> 2))) & 3u;
    d = f16at(b + 108u) * float(int(lo4 | (hi2 << 4)) - 32);
    m = 0.0;
    uint qo = b + 32u + half_ * 32u + l;
    uint hs = half_ * 4u + g;
    // q = low 2 bits + 4 * hmask bit - 4, per byte.
    uint lo0 = (bytes4(qo) >> (2u * g)) & 0x03030303u, lo1 = (bytes4(qo + 4u) >> (2u * g)) & 0x03030303u;
    uint hm0 = (bytes4(b + l) >> hs) & 0x01010101u, hm1 = (bytes4(b + l + 4u) >> hs) & 0x01010101u;
    q0 = sub_bytes(lo0 | (hm0 << 2), 0x04040404u);
    q1 = sub_bytes(lo1 | (hm1 << 2), 0x04040404u);
#elif defined(IQ4_NL) || defined(IQ4_XS)
#if defined(IQ4_NL)
    uint b = rb + (k0 >> 5) * 18u;
    d = f16at(b);
    uint qo = b + 2u;
    uint p = k0 & 31u;
    uint so = qo + (p & 15u);
    uint qw0 = bytes4(so);
    uint qw1 = bytes4(so + 4u);
#else
    // 136-byte blocks are 4-byte aligned: d, scales_h, scales_l and the 8 packed nibble bytes are four aligned word loads.
    uint b = rb + (k0 >> 8) * 136u;
    uint ib = (k0 >> 5) & 7u;
    uint wb = b >> 2;
    uint w0 = w32[wb];
    uint w1 = w32[wb + 1u];
    int ls = int((w1 >> (4u * ib)) & 0xFu) | int(((w0 >> (16u + 2u * ib)) & 3u) << 4);
    d = unpackHalf2x16(w0).x * float(ls - 32);
    uint p = k0 & 31u;
    uint sw = (b + 8u + ib * 16u + (p & 15u)) >> 2;
    uint qw0 = w32[sw];
    uint qw1 = w32[sw + 1u];
#endif
    m = 0.0;
    uint nsh = (p >> 4) * 4u;
    q0 = pack4(
        int(TBL(1920u + ((qw0 >> nsh) & 0xFu))),
        int(TBL(1920u + ((qw0 >> (8u + nsh)) & 0xFu))),
        int(TBL(1920u + ((qw0 >> (16u + nsh)) & 0xFu))),
        int(TBL(1920u + ((qw0 >> (24u + nsh)) & 0xFu)))
    );
    q1 = pack4(
        int(TBL(1920u + ((qw1 >> nsh) & 0xFu))),
        int(TBL(1920u + ((qw1 >> (8u + nsh)) & 0xFu))),
        int(TBL(1920u + ((qw1 >> (16u + nsh)) & 0xFu))),
        int(TBL(1920u + ((qw1 >> (24u + nsh)) & 0xFu)))
    );
#elif defined(IQ3_S) || defined(IQ3_XXS) || defined(IQ2_XS) || defined(IQ2_S) || defined(IQ2_XXS)
    // 256-weight superblock grid formats: 8 weights = 8 unsigned grid bytes with sign bits.
    uint t = (k0 & 255u) >> 3;
    uint ib32 = t >> 2;
    uint l = t & 3u;
    uint glo, ghi, sg;
#if defined(IQ3_S)
    uint b = rb + (k0 >> 8) * 110u;
    uint sc = uint(w[b + 106u + (ib32 >> 1)]);
    d = f16at(b) * float(1u + 2u * (((ib32 & 1u) == 0u) ? (sc & 0xFu) : (sc >> 4)));
    uint qh = uint(w[b + 66u + ib32]);
    uint i1 = uint(w[b + 2u + 2u * t]) | ((qh << (8u - 2u * l)) & 256u);
    uint i2 = uint(w[b + 2u + 2u * t + 1u]) | ((qh << (7u - 2u * l)) & 256u);
    glo = TBL(1280u + i1);
    ghi = TBL(1280u + i2);
    sg = uint(w[b + 74u + t]);
#elif defined(IQ3_XXS)
    uint b = rb + (k0 >> 8) * 98u;
    uint aux32 = bytes4(b + 66u + ib32 * 4u);
    d = f16at(b) * (0.5 + float(aux32 >> 28)) * 0.5;
    sg = TBL(1792u + ((aux32 >> (7u * l)) & 127u));
    glo = TBL(1024u + uint(w[b + 2u + 2u * t]));
    ghi = TBL(1024u + uint(w[b + 2u + 2u * t + 1u]));
#elif defined(IQ2_XS)
    uint b = rb + (k0 >> 8) * 74u;
    uint sc = uint(w[b + 66u + ib32]);
    d = f16at(b) * (0.5 + float((l < 2u) ? (sc & 0xFu) : (sc >> 4))) * 0.25;
    uint qo = b + 2u + 2u * t;
    uint q = uint(w[qo]) | (uint(w[qo + 1u]) << 8);
    uint gidx = q & 511u;
    glo = TBL(2u * gidx);
    ghi = TBL(2u * gidx + 1u);
    sg = TBL(1792u + (q >> 9));
#elif defined(IQ2_S)
    uint b = rb + (k0 >> 8) * 82u;
    uint sc = uint(w[b + 74u + ib32]);
    d = f16at(b) * (0.5 + float((l < 2u) ? (sc & 0xFu) : (sc >> 4))) * 0.25;
    uint qhb = uint(w[b + 66u + ib32]);
    uint gidx = uint(w[b + 2u + t]) | ((qhb << (8u - 2u * l)) & 0x300u);
    glo = TBL(2448u + 2u * gidx);
    ghi = TBL(2448u + 2u * gidx + 1u);
    sg = uint(w[b + 34u + t]);
#else
    uint b = rb + (k0 >> 8) * 66u;
    uint a0 = bytes4(b + 2u + ib32 * 8u);
    uint a1 = bytes4(b + 6u + ib32 * 8u);
    d = f16at(b) * (0.5 + float(a1 >> 28)) * 0.25;
    uint gidx = (a0 >> (8u * l)) & 0xFFu;
    glo = TBL(1936u + 2u * gidx);
    ghi = TBL(1936u + 2u * gidx + 1u);
    sg = TBL(1792u + ((a1 >> (7u * l)) & 127u));
#endif
    m = 0.0;
    // Grid bytes are nonzero and < 0x80, so the signs apply packed (no per-byte unpacking).
    q0 = apply_signs4(glo, sg);
    q1 = apply_signs4(ghi, sg >> 4);
#elif defined(IQ1_S) || defined(IQ1_M)
    // Weights are dl * (g + delta) with grid g in {-1, 0, 1} and delta = +-1/8: exact as
    // integers 8 g +- 1 with d = dl / 8.
    uint ib = (k0 >> 5) & 7u;
    uint l = (k0 >> 3) & 3u;
    float dl;
    bool neg;
    uint gidx;
#if defined(IQ1_S)
    uint b = rb + (k0 >> 8) * 50u;
    uint qhb = uint(w[b + 34u + 2u * ib]) | (uint(w[b + 35u + 2u * ib]) << 8);
    dl = f16at(b) * float(2u * ((qhb >> 12) & 7u) + 1u);
    neg = (qhb & 0x8000u) != 0u;
    gidx = uint(w[b + 2u + ib * 4u + l]) | (((qhb >> (3u * l)) & 7u) << 8);
#else
    uint b = rb + (k0 >> 8) * 56u;
    uint sc0 = uint(w[b + 48u]) | (uint(w[b + 49u]) << 8);
    uint sc1 = uint(w[b + 50u]) | (uint(w[b + 51u]) << 8);
    uint sc2 = uint(w[b + 52u]) | (uint(w[b + 53u]) << 8);
    uint sc3 = uint(w[b + 54u]) | (uint(w[b + 55u]) << 8);
    uint dbits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    float dsup = unpackHalf2x16(dbits).x;
    uint s16 = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
    uint ssh = 6u * (ib & 1u) + ((l < 2u) ? 0u : 3u);
    dl = dsup * float(2u * ((s16 >> ssh) & 7u) + 1u);
    uint qb = uint(w[b + 32u + ib * 2u + (l >> 1)]);
    uint hi = (l & 1u) == 0u ? ((qb << 8) & 0x700u) : ((qb << 4) & 0x700u);
    gidx = uint(w[b + ib * 4u + l]) | hi;
    uint dbit = (l & 1u) == 0u ? 0x08u : 0x80u;
    neg = (qb & dbit) != 0u;
#endif
    d = dl * 0.125;
    m = 0.0;
    // Pre-transformed grid (bytes 8 (g + 1), g in {-1, 0, 1}): 8 g +- 1 = 8 (g + 1) - (7 or 9).
    uint c = neg ? 0x09090909u : 0x07070707u;
    q0 = sub_bytes(TBL(8592u + 2u * gidx), c);
    q1 = sub_bytes(TBL(8592u + 2u * gidx + 1u), c);
#elif defined(MXFP4)
    // 17-byte blocks of 32: E8M0 exponent byte + 16 nibble bytes (low = 0..15, high = 16..31).
    uint b = rb + (k0 >> 5) * 17u;
    uint l = k0 & 31u;
    uint e = uint(w[b]);
    d = uintBitsToFloat((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u));
    m = 0.0;
    uint qo = b + 1u + (l & 15u);
    uint sh = (l >> 4) * 4u;
    int v[8];
    for (uint i = 0u; i < 8u; i++) {
        uint q = (uint(w[qo + i]) >> sh) & 0xFu;
        int mag = int((0xC8643210u >> (4u * (q & 7u))) & 0xFu);   // {0,1,2,3,4,6,8,12}
        v[i] = (q >= 8u) ? -mag : mag;
    }
    q0 = pack4(v[0], v[1], v[2], v[3]);
    q1 = pack4(v[4], v[5], v[6], v[7]);
#elif defined(NVFP4)
    // 36-byte blocks of 64: 4 UE4M3 scales (one per 16) + E2M1 nibbles. E2M1 magnitudes are
    // {0, .5, 1, 1.5, 2, 3, 4, 6}: exact as integers {0, 1, 2, 3, 4, 6, 8, 12} with d = scale / 2.
    uint b = rb + (k0 >> 6) * 36u;
    uint sbk = (k0 >> 4) & 3u;
    uint sh = ((k0 >> 3) & 1u) * 4u;
    uint sv = uint(w[b + sbk]);
    d = 0.0;
    if (sv != 0u && sv != 0x7Fu) {
        int e = int((sv >> 3) & 0xFu);
        float mm = float(sv & 7u);
        d = ((e == 0) ? (mm * exp2(-9.0)) : ((1.0 + mm * 0.125) * exp2(float(e - 7)))) * 0.5;
    }
    m = 0.0;
    uint qo = b + 4u + sbk * 8u;
    int v[8];
    for (uint i = 0u; i < 8u; i++) {
        uint q = (uint(w[qo + i]) >> sh) & 0xFu;
        int mag = int((0xC8643210u >> (4u * (q & 7u))) & 0xFu);   // {0,1,2,3,4,6,8,12}
        v[i] = (q >= 8u) ? -mag : mag;
    }
    q0 = pack4(v[0], v[1], v[2], v[3]);
    q1 = pack4(v[4], v[5], v[6], v[7]);
#elif defined(PTQ1_0)
    // 28-byte blocks of 128 ternary weights (4-byte aligned): qs[24] (5 trits/byte) + qh[2] (4 trits/byte) + f16 d.
    uint wb = (rb + (k0 >> 7) * 28u) >> 2;
    uint sub = k0 & 127u;
    uint tail = w32[wb + 6u];
    d = unpackHalf2x16(tail >> 16).x;
    m = 0.0;
    if (sub < 80u) {
        uint n = sub >> 4;
        uint wo = wb + ((sub & 15u) >> 2);
        uint w0 = w32[wo], w1 = w32[wo + 1u];
        q0 = ptq_trit4(ptq_pow3(w0 & 0x00FF00FFu, n), ptq_pow3((w0 >> 8) & 0x00FF00FFu, n));
        q1 = ptq_trit4(ptq_pow3(w1 & 0x00FF00FFu, n), ptq_pow3((w1 >> 8) & 0x00FF00FFu, n));
    } else if (sub < 120u) {
        uint n = (sub - 80u) >> 3;
        uint w0 = w32[wb + 4u], w1 = w32[wb + 5u];
        q0 = ptq_trit4(ptq_pow3(w0 & 0x00FF00FFu, n), ptq_pow3((w0 >> 8) & 0x00FF00FFu, n));
        q1 = ptq_trit4(ptq_pow3(w1 & 0x00FF00FFu, n), ptq_pow3((w1 >> 8) & 0x00FF00FFu, n));
    } else {
        ptq_qh(tail, q0, q1);
    }
#elif defined(Q2_0)
    // 18-byte blocks of 64: f16 scale + 16 bytes of 2-bit codes (weight = code - 1), low bits first.
    uint b = rb + (k0 >> 6) * 18u;
    d = f16at(b);
    m = 0.0;
    uint v = u16at(b + 2u + ((k0 & 63u) >> 2));
    q0 = q2_4(v & 0xFFu);
    q1 = q2_4(v >> 8);
#else
#error "dequant_i8.glsl: unsupported weight format"
#endif
}


// ---------------------------------------------------------------------------------------------
// dqi32(rb, blk, q, dm): whole 32-weight block `blk` of the row at rb for the decode matvec:
// weights = d_h * q[i] - m_h with h = i / 4 (16-weight halves), dm = (d0, d1, m0, m1).
// One address / scale computation and a few wide loads per block (decode is instruction-bound).
#if defined(IQ2_XXS) || defined(IQ2_XS) || defined(IQ2_S) || defined(IQ3_XXS) || defined(IQ3_S) || defined(IQ1_S) || defined(IQ1_M) || defined(Q4_K) || defined(Q5_K) || defined(Q6_K) || defined(Q2_K) || defined(Q3_K) || defined(IQ4_XS) || defined(IQ4_NL) || defined(MXFP4) || defined(NVFP4) || defined(PTQ1_0) || defined(Q8_0) || defined(Q5_0) || defined(Q4_0) || defined(Q5_1) || defined(Q2_0)
#define HAS_DQI32
// 1 -> 4 bytes expansion helpers
uint byte_of(uint w4, uint i) { return (w4 >> (8u * i)) & 0xFFu; }
#if defined(NVFP4) || defined(MXFP4)
uint nvfp4_pack4(uint ww, uint sh) {
    uint n0 = (ww >> sh) & 0xFu;
    int m0 = int((0xC8643210u >> (4u * (n0 & 7u))) & 0xFu);
    int v0 = (n0 >= 8u) ? -m0 : m0;
    uint n1 = (ww >> (8u + sh)) & 0xFu;
    int m1 = int((0xC8643210u >> (4u * (n1 & 7u))) & 0xFu);
    int v1 = (n1 >= 8u) ? -m1 : m1;
    uint n2 = (ww >> (16u + sh)) & 0xFu;
    int m2 = int((0xC8643210u >> (4u * (n2 & 7u))) & 0xFu);
    int v2 = (n2 >= 8u) ? -m2 : m2;
    uint n3 = (ww >> (24u + sh)) & 0xFu;
    int m3 = int((0xC8643210u >> (4u * (n3 & 7u))) & 0xFu);
    int v3 = (n3 >= 8u) ? -m3 : m3;
    return pack4(v0, v1, v2, v3);
}
#endif
void dqi32(uint rb, uint blk, out uint q[8], out vec4 dm) {
    uint ib = blk & 7u;            // 32-block within the 256-weight superblock
#if defined(IQ2_XXS)
    uint b = rb + (blk >> 3) * 66u;
    uint o = b + 2u + ib * 8u;
    uint a0 = bytes4(o), a1 = bytes4(o + 4u);
    float d = f16at(b) * (0.5 + float(a1 >> 28)) * 0.25;
    for (uint l = 0u; l < 4u; l++) {
        uint gidx = byte_of(a0, l);
#ifdef SMASK_LO
        SIGNED2(TBL(1936u + 2u * gidx), TBL(1936u + 2u * gidx + 1u), (a1 >> (7u * l)) & 127u, q[2u * l], q[2u * l + 1u])
#else
        uint sg = TBL(1792u + ((a1 >> (7u * l)) & 127u));
        q[2u * l] = apply_signs4(TBL(1936u + 2u * gidx), sg);
        q[2u * l + 1u] = apply_signs4(TBL(1936u + 2u * gidx + 1u), sg >> 4);
#endif
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(IQ2_XS)
    uint b = rb + (blk >> 3) * 74u;
    uint o = b + 2u + ib * 8u;
    uint oa = o >> 2;
    uint t0 = w32[oa];
    uint t1 = w32[oa + 1u];
    uint qq0, qq1, qq2, qq3;
    if ((o & 2u) == 0u) {
        qq0 = t0 & 0xFFFFu;
        qq1 = t0 >> 16;
        qq2 = t1 & 0xFFFFu;
        qq3 = t1 >> 16;
    } else {
        uint t2 = w32[oa + 2u];
        qq0 = t0 >> 16;
        qq1 = t1 & 0xFFFFu;
        qq2 = t1 >> 16;
        qq3 = t2 & 0xFFFFu;
    }
    uint so = b + 66u + ib;
    uint sc = (w32[so >> 2] >> ((so & 3u) << 3)) & 0xFFu;
    float d = f16at(b) * 0.25;
#ifdef SMASK_LO
    SIGNED2(TBL(2u * (qq0 & 511u)), TBL(2u * (qq0 & 511u) + 1u), qq0 >> 9, q[0], q[1])
    SIGNED2(TBL(2u * (qq1 & 511u)), TBL(2u * (qq1 & 511u) + 1u), qq1 >> 9, q[2], q[3])
    SIGNED2(TBL(2u * (qq2 & 511u)), TBL(2u * (qq2 & 511u) + 1u), qq2 >> 9, q[4], q[5])
    SIGNED2(TBL(2u * (qq3 & 511u)), TBL(2u * (qq3 & 511u) + 1u), qq3 >> 9, q[6], q[7])
#else
    uint qqs[4] = uint[4](qq0, qq1, qq2, qq3);
    for (uint l = 0u; l < 4u; l++) {
        uint qq = qqs[l];
        uint gidx = qq & 511u;
        uint sg = TBL(1792u + (qq >> 9));
        q[2u * l] = apply_signs4(TBL(2u * gidx), sg);
        q[2u * l + 1u] = apply_signs4(TBL(2u * gidx + 1u), sg >> 4);
    }
#endif
    dm = vec4(d * (0.5 + float(sc & 0xFu)), d * (0.5 + float(sc >> 4)), 0.0, 0.0);
#elif defined(IQ2_S)
    uint b = rb + (blk >> 3) * 82u;
    uint qs = bytes4(b + 2u + ib * 4u);
    uint sgw = bytes4(b + 34u + ib * 4u);
    uint qhb = uint(w[b + 66u + ib]);
    uint sc = uint(w[b + 74u + ib]);
    float d = f16at(b) * 0.25;
    for (uint l = 0u; l < 4u; l++) {
        uint gidx = byte_of(qs, l) | ((qhb << (8u - 2u * l)) & 0x300u);
#ifdef SMASK_LO
        SIGNED2(TBL(2448u + 2u * gidx), TBL(2448u + 2u * gidx + 1u), byte_of(sgw, l), q[2u * l], q[2u * l + 1u])
#else
        uint sg = byte_of(sgw, l);
        q[2u * l] = apply_signs4(TBL(2448u + 2u * gidx), sg);
        q[2u * l + 1u] = apply_signs4(TBL(2448u + 2u * gidx + 1u), sg >> 4);
#endif
    }
    dm = vec4(d * (0.5 + float(sc & 0xFu)), d * (0.5 + float(sc >> 4)), 0.0, 0.0);
#elif defined(IQ3_XXS)
    uint b = rb + (blk >> 3) * 98u;
    uint o = b + 2u + ib * 8u;
    uint w0 = bytes4(o), w1 = bytes4(o + 4u);
    uint aux32 = bytes4(b + 66u + ib * 4u);
    float d = f16at(b) * (0.5 + float(aux32 >> 28)) * 0.5;
    for (uint l = 0u; l < 4u; l++) {
        uint ww = (l < 2u) ? w0 : w1;
        uint sh = 16u * (l & 1u);
#ifdef SMASK_LO
        SIGNED2(TBL(1024u + ((ww >> sh) & 0xFFu)), TBL(1024u + ((ww >> (sh + 8u)) & 0xFFu)), (aux32 >> (7u * l)) & 127u, q[2u * l], q[2u * l + 1u])
#else
        uint sg = TBL(1792u + ((aux32 >> (7u * l)) & 127u));
        q[2u * l] = apply_signs4(TBL(1024u + ((ww >> sh) & 0xFFu)), sg);
        q[2u * l + 1u] = apply_signs4(TBL(1024u + ((ww >> (sh + 8u)) & 0xFFu)), sg >> 4);
#endif
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(IQ3_S)
    uint b = rb + (blk >> 3) * 110u;
    uint o = b + 2u + ib * 8u;
    uint w0 = bytes4(o), w1 = bytes4(o + 4u);
    uint sgw = bytes4(b + 74u + ib * 4u);
    uint qh = uint(w[b + 66u + ib]);
    uint sc = uint(w[b + 106u + (ib >> 1)]);
    float d = f16at(b) * float(1u + 2u * (((ib & 1u) == 0u) ? (sc & 0xFu) : (sc >> 4)));
    for (uint l = 0u; l < 4u; l++) {
        uint ww = (l < 2u) ? w0 : w1;
        uint sh = 16u * (l & 1u);
        uint i1 = ((ww >> sh) & 0xFFu) | ((qh << (8u - 2u * l)) & 256u);
        uint i2 = ((ww >> (sh + 8u)) & 0xFFu) | ((qh << (7u - 2u * l)) & 256u);
#ifdef SMASK_LO
        SIGNED2(TBL(1280u + i1), TBL(1280u + i2), byte_of(sgw, l), q[2u * l], q[2u * l + 1u])
#else
        uint sg = byte_of(sgw, l);
        q[2u * l] = apply_signs4(TBL(1280u + i1), sg);
        q[2u * l + 1u] = apply_signs4(TBL(1280u + i2), sg >> 4);
#endif
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(IQ1_S)
    uint b = rb + (blk >> 3) * 50u;
    uint qs = bytes4(b + 2u + ib * 4u);
    uint qhb = u16at(b + 34u + 2u * ib);
    float d = f16at(b) * float(2u * ((qhb >> 12) & 7u) + 1u) * 0.125;
    uint c = ((qhb & 0x8000u) != 0u) ? 0x09090909u : 0x07070707u;
    for (uint l = 0u; l < 4u; l++) {
        uint gidx = byte_of(qs, l) | (((qhb >> (3u * l)) & 7u) << 8);
        // Pre-transformed grid: bytes 8 (g + 1); 8 g +- 1 = 8 (g + 1) - (7 or 9).
        q[2u * l] = sub_bytes(TBL(8592u + 2u * gidx), c);
        q[2u * l + 1u] = sub_bytes(TBL(8592u + 2u * gidx + 1u), c);
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(IQ1_M)
    uint b = rb + (blk >> 3) * 56u;
    uint qs = bytes4(b + ib * 4u);
    uint sca = w32[(b + 48u) >> 2], scb = w32[(b + 52u) >> 2];   // 56-byte superblocks: aligned
    uint sc0 = sca & 0xFFFFu, sc1 = sca >> 16, sc2 = scb & 0xFFFFu, sc3 = scb >> 16;
    float dsup = unpackHalf2x16((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u)).x;
    uint s16 = (ib < 2u) ? sc0 : ((ib < 4u) ? sc1 : ((ib < 6u) ? sc2 : sc3));
    uint ssh = 6u * (ib & 1u);
    uint qb01 = u16at(b + 32u + ib * 2u);
    uint qb0 = qb01 & 0xFFu, qb1 = qb01 >> 8;
    for (uint l = 0u; l < 4u; l++) {
        uint qb = (l < 2u) ? qb0 : qb1;
        uint hi = (l & 1u) == 0u ? ((qb << 8) & 0x700u) : ((qb << 4) & 0x700u);
        uint gidx = byte_of(qs, l) | hi;
        bool neg = (qb & ((l & 1u) == 0u ? 0x08u : 0x80u)) != 0u;
        uint c = neg ? 0x09090909u : 0x07070707u;
        // Pre-transformed grid: bytes 8 (g + 1); 8 g +- 1 = 8 (g + 1) - (7 or 9).
        q[2u * l] = sub_bytes(TBL(8592u + 2u * gidx), c);
        q[2u * l + 1u] = sub_bytes(TBL(8592u + 2u * gidx + 1u), c);
    }
    dm = vec4(dsup * float(2u * ((s16 >> ssh) & 7u) + 1u), dsup * float(2u * ((s16 >> (ssh + 3u)) & 7u) + 1u), 0.0, 0.0) * 0.125;
#elif defined(IQ4_XS)
    // 136-byte superblocks are 4-byte aligned: d, scales_h, scales_l are two aligned word loads.
    uint b = rb + (blk >> 3) * 136u;
    uint wb = b >> 2;
    uint w0 = w32[wb];
    uint w1 = w32[wb + 1u];
    int ls = int((w1 >> (4u * ib)) & 0xFu) | int(((w0 >> (16u + 2u * ib)) & 3u) << 4);
    float d = unpackHalf2x16(w0).x * float(ls - 32);
    uint qo = wb + 2u + ib * 4u;
    for (uint wv = 0u; wv < 4u; wv++) {
        uint ww = w32[qo + wv];
        // bytes 4wv..4wv+3 hold weights 4wv.. (low nibble) and 16 + 4wv.. (high nibble)
        q[wv] = pack4(int(TBL(1920u + (ww & 0xFu))), int(TBL(1920u + ((ww >> 8) & 0xFu))),
                      int(TBL(1920u + ((ww >> 16) & 0xFu))), int(TBL(1920u + ((ww >> 24) & 0xFu))));
        q[wv + 4u] = pack4(int(TBL(1920u + ((ww >> 4) & 0xFu))), int(TBL(1920u + ((ww >> 12) & 0xFu))),
                           int(TBL(1920u + ((ww >> 20) & 0xFu))), int(TBL(1920u + (ww >> 28))));
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(Q4_K) || defined(Q5_K)
#if defined(Q4_K)
    uint b = rb + (blk >> 3) * 144u;
#else
    uint b = rb + (blk >> 3) * 176u;
#endif
    uint j = ib;
    // The 12 scale bytes (b + 4 .. b + 15, aligned) as three words.
    uint s0w = w32[(b >> 2) + 1u], s1w = w32[(b >> 2) + 2u], s2w = w32[(b >> 2) + 3u];
    uint bsh = (j & 3u) << 3;
    uint b0 = (s0w >> bsh) & 0xFFu, b1 = (s1w >> bsh) & 0xFFu, b2 = (s2w >> bsh) & 0xFFu;
    uint sc, mn;
    if (j < 4u) {
        sc = b0 & 63u;
        mn = b1 & 63u;
    } else {
        sc = (b2 & 0xFu) | ((b0 >> 6) << 4);
        mn = (b2 >> 4) | ((b1 >> 6) << 4);
    }
    uint dd = w32[b >> 2];
    vec2 dmv = unpackHalf2x16(dd);
    float d = dmv.x * float(sc);
    float m = dmv.y * float(mn);
    uint sh = (j & 1u) * 4u;
#if defined(Q4_K)
    uint qo = (b + 16u + (j >> 1) * 32u) >> 2;
    for (uint wv = 0u; wv < 8u; wv++) q[wv] = (w32[qo + wv] >> sh) & 0x0F0F0F0Fu;
#else
    uint qo = (b + 48u + (j >> 1) * 32u) >> 2;
    uint ho = (b + 16u) >> 2;
    for (uint wv = 0u; wv < 8u; wv++)
        q[wv] = ((w32[qo + wv] >> sh) & 0x0F0F0F0Fu) | (((w32[ho + wv] >> j) & 0x01010101u) << 4);
#endif
    dm = vec4(d, d, m, m);
#elif defined(Q6_K)
    uint b = rb + (blk >> 3) * 210u;
    uint half_ = ib >> 2;
    uint g = ib & 3u;
    uint qlo = b + half_ * 64u + (g & 1u) * 32u;
    uint qho = b + 128u + half_ * 32u;
    uint sl = (g >> 1) * 4u;
    uint sh = g * 2u;
    // 210-byte superblocks sit at offset 0 or 2 mod 4 (qlo / qho share it): decode aligned words
    // (per-byte ops), then realign each result once.
    uint ash = (b & 3u) << 3;
    uint la = qlo >> 2, ha = qho >> 2;
    uint prev = ((w32[la] >> sl) & 0x0F0F0F0Fu) | (((w32[ha] >> sh) & 0x03030303u) << 4);
    for (uint wv = 0u; wv < 8u; wv++) {
        uint next = ((w32[la + wv + 1u] >> sl) & 0x0F0F0F0Fu) | (((w32[ha + wv + 1u] >> sh) & 0x03030303u) << 4);
        q[wv] = sub_bytes((prev >> ash) | ((next << 1) << (31u - ash)), 0x20202020u);
        prev = next;
    }
    float d = f16at(b + 208u);
    uint s16 = u16at(b + 192u + half_ * 8u + 2u * g);
    dm = vec4(d * float(int(s16 << 24) >> 24), d * float(int(s16 << 16) >> 24), 0.0, 0.0);
#elif defined(Q2_K)
    uint b = rb + (blk >> 3) * 84u;
    uint half_ = ib >> 2;
    uint g = ib & 3u;
    uint s01 = u16at(b + half_ * 8u + 2u * g);
    uint s0 = s01 & 0xFFu, s1 = s01 >> 8;
    uint qo = (b + 16u + half_ * 32u) >> 2;
    for (uint wv = 0u; wv < 8u; wv++) q[wv] = ((w32[qo + wv] >> (2u * g)) & 0x03030303u) * ((wv < 4u) ? (s0 & 0xFu) : (s1 & 0xFu));
    uint dd = w32[(b + 80u) >> 2];
    vec2 dmv = unpackHalf2x16(dd);
    float d = dmv.x, dmin = dmv.y;
    dm = vec4(d, d, dmin * float(s0 >> 4), dmin * float(s1 >> 4));
#elif defined(Q3_K)
    uint b = rb + (blk >> 3) * 110u;
    uint half_ = ib >> 2;
    uint g = ib & 3u;
    uint qo = b + 32u + half_ * 32u;
    uint hs = half_ * 4u + g;
    // Decode from aligned words (all ops are per byte), then realign each result once instead of
    // realigning both inputs (qo and b share their offset mod 4).
    uint sh = (b & 3u) << 3;
    uint qa = qo >> 2, ha = b >> 2;
    uint prev = ((w32[qa] >> (2u * g)) & 0x03030303u) | (((w32[ha] >> hs) & 0x01010101u) << 2);
    for (uint wv = 0u; wv < 8u; wv++) {
        uint next = ((w32[qa + wv + 1u] >> (2u * g)) & 0x03030303u) | (((w32[ha + wv + 1u] >> hs) & 0x01010101u) << 2);
        q[wv] = sub_bytes((prev >> sh) | ((next << 1) << (31u - sh)), 0x04040404u);
        prev = next;
    }
    float d = f16at(b + 108u);
    // The 12 scale bytes as three words (byte loads cost ~28% of the kernel time).
    uint s01 = bytes4(b + 96u + 4u * (g >> 1));   // bytes 96 + is (is & 7 = 2g + h < 8)
    uint s2w = bytes4(b + 104u);
    float dh[2];
    for (uint h = 0u; h < 2u; h++) {
        uint is = half_ * 8u + 2u * g + h;
        uint lo4 = (s01 >> (8u * (is & 3u) + 4u * half_)) & 0xFu;
        uint hi2 = (s2w >> (8u * (is & 3u) + 2u * (is >> 2))) & 3u;
        dh[h] = d * float(int(lo4 | (hi2 << 4)) - 32);
    }
    dm = vec4(dh[0], dh[1], 0.0, 0.0);
#elif defined(PTQ1_0)
    // 28-byte blocks are 4-byte aligned: qs[0..23] = 6 words, qh[0..1] + f16 d = word 6.
    uint wb = (rb + (blk >> 2) * 28u) >> 2;
    uint s4 = blk & 3u;
    uint tail = w32[wb + 6u];
    float d = unpackHalf2x16(tail >> 16).x;
    if (s4 < 3u) {
        for (uint wv = 0u; wv < 4u; wv++) {
            uint ww = w32[wb + wv];
            uint lo = ww & 0x00FF00FFu;
            uint hi = (ww >> 8) & 0x00FF00FFu;
            if (s4 == 1u) {
                lo = (lo + (lo << 3)) & 0x00FF00FFu;
                hi = (hi + (hi << 3)) & 0x00FF00FFu;
            } else if (s4 == 2u) {
                lo = (lo + (lo << 4) + (lo << 6)) & 0x00FF00FFu;
                hi = (hi + (hi << 4) + (hi << 6)) & 0x00FF00FFu;
            }
            q[wv] = ptq_step4(lo, hi);
            if (s4 < 2u) q[wv + 4u] = ptq_trit4(lo, hi);
        }
    }
    if (s4 >= 2u) {
        for (uint wv = 0u; wv < 2u; wv++) {
            uint ww = w32[wb + 4u + wv];
            uint lo = ww & 0x00FF00FFu;
            uint hi = (ww >> 8) & 0x00FF00FFu;
            if (s4 == 3u) {
                lo = (lo + (lo << 3)) & 0x00FF00FFu;
                hi = (hi + (hi << 3)) & 0x00FF00FFu;
            }
            uint a = ptq_step4(lo, hi);
            uint b = ptq_step4(lo, hi);
            if (s4 == 2u) {
                q[4u + wv] = a;
                q[6u + wv] = b;
            } else {
                q[wv]      = a;
                q[2u + wv] = b;
                q[4u + wv] = ptq_trit4(lo, hi);
            }
        }
        if (s4 == 3u) {
            ptq_qh(tail, q[6u], q[7u]);
        }
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(Q5_1)
    uint wb = (rb + blk * 24u) >> 2;
    vec2 dm2 = unpackHalf2x16(w32[wb]);
    uint qh = w32[wb + 1u];
    for (uint wv = 0u; wv < 4u; wv++) {
        uint ww = w32[wb + 2u + wv];
        uint lo = ww & 0x0F0F0F0Fu;
        uint hi = (ww >> 4) & 0x0F0F0F0Fu;
        q[wv] = lo | (((((qh >> (4u * wv)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4);
        q[wv + 4u] = hi | (((((qh >> (16u + 4u * wv)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4);
    }
    dm = vec4(dm2.x, dm2.x, -dm2.y, -dm2.y);
#elif defined(Q5_0) || defined(Q4_0)
    // 22-byte Q5_0 / 18-byte Q4_0 blocks (see dqi8): low nibbles are weights 0..15, high nibbles
    // 16..31; Q5_0's 32-bit qh adds 16 per set bit.
#ifdef Q5_0
    uint b = rb + blk * 22u;
    uint qo = b + 6u;
    uint qh = u16at(b + 2u) | (u16at(b + 4u) << 16);
#else
    uint b = rb + blk * 18u;
    uint qo = b + 2u;
#endif
    float d = f16at(b);
    for (uint wv = 0u; wv < 4u; wv++) {
        uint ww = bytes4(qo + wv * 4u);
        uint lo = ww & 0x0F0F0F0Fu;
        uint hi = (ww >> 4) & 0x0F0F0F0Fu;
#ifdef Q5_0
        lo |= ((((qh >> (4u * wv)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
        hi |= ((((qh >> (16u + 4u * wv)) & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
        q[wv] = sub_bytes(lo, 0x10101010u);
        q[wv + 4u] = sub_bytes(hi, 0x10101010u);
#else
        q[wv] = sub_bytes(lo, 0x08080808u);
        q[wv + 4u] = sub_bytes(hi, 0x08080808u);
#endif
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(Q8_0)
    // 34-byte blocks: f16 scale + 32 int8 weights. Four bytes per q word, no min term.
    uint b = rb + blk * 34u;
    float d = f16at(b);
    for (uint l = 0u; l < 8u; l++) q[l] = bytes4(b + 2u + l * 4u);
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(IQ4_NL)
    // 18-byte blocks: f16 scale + 16 nibble bytes (low nibbles = 0..15, high nibbles = 16..31).
    uint b = rb + blk * 18u;
    float d = f16at(b);
    uint qo = b + 2u;
    for (uint wv = 0u; wv < 4u; wv++) {
        uint ww = bytes4(qo + wv * 4u);
        q[wv] = pack4(int(TBL(1920u + (ww & 0xFu))), int(TBL(1920u + ((ww >> 8) & 0xFu))),
                      int(TBL(1920u + ((ww >> 16) & 0xFu))), int(TBL(1920u + ((ww >> 24) & 0xFu))));
        q[wv + 4u] = pack4(int(TBL(1920u + ((ww >> 4) & 0xFu))), int(TBL(1920u + ((ww >> 12) & 0xFu))),
                           int(TBL(1920u + ((ww >> 20) & 0xFu))), int(TBL(1920u + (ww >> 28))));
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(Q2_0)
    // 18-byte blocks of 64: half a block here, two words of 2-bit codes.
    uint b = rb + (blk >> 1) * 18u;
    float d = f16at(b);
    for (uint h = 0u; h < 2u; h++) {
        uint ww = bytes4(b + 2u + (blk & 1u) * 8u + 4u * h);
        for (uint i = 0u; i < 4u; i++) q[4u * h + i] = q2_4(byte_of(ww, i));
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(MXFP4)
    // 17-byte blocks of 32: 1 E8M0 scale + 16 nibble bytes (low = 0..15, high = 16..31).
    uint b = rb + blk * 17u;
    uint e = uint(w[b]);
    float d = uintBitsToFloat((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u));
    uint qo = b + 1u;
    for (uint wv = 0u; wv < 4u; wv++) {
        uint ww = bytes4(qo + 4u * wv);
        q[wv]      = nvfp4_pack4(ww, 0u);
        q[wv + 4u] = nvfp4_pack4(ww, 4u);
    }
    dm = vec4(d, d, 0.0, 0.0);
#elif defined(NVFP4)
    // 36-byte blocks of 64 (4-byte aligned): 4 UE4M3 scales (1 per 16) + 32 nibble bytes.
    uint bw = (rb + (blk >> 1) * 36u) >> 2;
    uint half_ = blk & 1u;
    uint scw = w32[bw];
    float dh[2];
    for (uint h = 0u; h < 2u; h++) {
        uint sv = (scw >> (8u * (half_ * 2u + h))) & 0xFFu;
        float d = 0.0;
        if (sv != 0u && sv != 0x7Fu) {
            int e = int((sv >> 3) & 0xFu);
            float mm = float(sv & 7u);
            d = ((e == 0) ? (mm * exp2(-9.0)) : ((1.0 + mm * 0.125) * exp2(float(e - 7)))) * 0.5;
        }
        dh[h] = d;
    }
    uint qo = bw + 1u + half_ * 4u;
    for (uint h = 0u; h < 2u; h++) {
        uint w0 = w32[qo + 2u * h];
        uint w1 = w32[qo + 2u * h + 1u];
        q[4u * h]      = nvfp4_pack4(w0, 0u);
        q[4u * h + 1u] = nvfp4_pack4(w1, 0u);
        q[4u * h + 2u] = nvfp4_pack4(w0, 4u);
        q[4u * h + 3u] = nvfp4_pack4(w1, 4u);
    }
    dm = vec4(dh[0], dh[1], 0.0, 0.0);
#endif
}
#endif
