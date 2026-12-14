//! Weight formats and the matrix kernels that read them.

use rayon::prelude::*;

use crate::gguf::GgmlType;

pub const QK8_0: usize = 32;
const Q8_0_BYTES: usize = 34; // f16 scale + 32 x i8

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if mant == 0 => sign,
        0 => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mant << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1; // may carry into the exponent, which is the correct rounding
    }
    sign | r as u16
}

#[inline]
fn read_f16(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// A 2-D weight matrix inside the model file: `rows` rows of `cols` contiguous values.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub data: &'a [u8],
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

/// A batch of activation vectors quantised to Q8_0 blocks, so they can be dotted
/// against Q8_0 weights with integer arithmetic. Buffers are reused between calls.
#[derive(Default)]
pub struct QuantizedBatch {
    pub n: usize,
    pub cols: usize,
    scales: Vec<f32>,
    quants: Vec<i8>,
    sums: Vec<i32>, // per block: sum of its int8 values (K-quant "min" terms need it)
    sums16: Vec<i32>, // per 16 values: their sum (Q2_K's mins, one per 16 values)
}

impl QuantizedBatch {
    /// The int8 values, the scale of each 32 and the sum of each 32's values (as the GPU kernels take them).
    pub fn parts(&self) -> (&[i8], &[f32], &[i32]) {
        (&self.quants, &self.scales, &self.sums)
    }

    pub fn quantize(&mut self, x: &[f32], cols: usize) {
        assert!(cols % QK8_0 == 0, "row length {cols} is not a multiple of {QK8_0}");
        self.n = x.len() / cols;
        self.cols = cols;
        self.scales.resize(x.len() / QK8_0, 0.0);
        self.quants.resize(x.len(), 0);
        self.sums.resize(x.len() / QK8_0, 0);
        self.sums16.resize(x.len() / 16, 0);
        for ((((chunk, q), d_out), s_out), s16) in x.chunks_exact(QK8_0).zip(self.quants.chunks_exact_mut(QK8_0)).zip(&mut self.scales).zip(&mut self.sums).zip(self.sums16.chunks_exact_mut(2)) {
            let (d, lo, hi) = quantize_block(chunk, q);
            (*d_out, *s_out) = (d, lo + hi);
            (s16[0], s16[1]) = (lo, hi);
        }
    }

    /// Sizes the buffers for `n` rows of `cols` (filled block by block elsewhere).
    fn shape(&mut self, n: usize, cols: usize) {
        self.n = n;
        self.cols = cols;
        self.scales.resize(n * cols / QK8_0, 0.0);
        self.quants.resize(n * cols, 0);
        self.sums.resize(n * cols / QK8_0, 0);
        self.sums16.resize(n * cols / 16, 0);
    }

    /// Block `u`'s quantisation (filled block by block): its scale and its two halves' sums.
    #[inline]
    fn set_block(&mut self, u: usize, (d, lo, hi): (f32, i32, i32)) {
        self.scales[u] = d;
        self.sums[u] = lo + hi;
        self.sums16[2 * u] = lo;
        self.sums16[2 * u + 1] = hi;
    }

    fn row(&self, b: usize) -> (&[f32], &[i8]) {
        let nb = self.cols / QK8_0;
        (&self.scales[b * nb..(b + 1) * nb], &self.quants[b * self.cols..(b + 1) * self.cols])
    }

    #[cfg(test)]
    pub fn row_parts(&self, b: usize) -> (&[f32], &[i8]) {
        self.row(b)
    }

    fn row3(&self, b: usize) -> XRow<'_> {
        let nb = self.cols / QK8_0;
        XRow { d: &self.scales[b * nb..(b + 1) * nb], q: &self.quants[b * self.cols..(b + 1) * self.cols], s: &self.sums[b * nb..(b + 1) * nb], s16: &self.sums16[2 * b * nb..2 * (b + 1) * nb] }
    }
}

/// One block of 32 values to int8: returns its scale and the sums of its two halves' int8 values.
#[inline]
fn quantize_block(x: &[f32], q: &mut [i8]) -> (f32, i32, i32) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut sum = [0i32; 2];
    for (i, (qv, v)) in q.iter_mut().zip(x).enumerate() {
        *qv = (v * inv).round() as i8;
        sum[i >> 4] += *qv as i32;
    }
    // the scale goes through f16 like ggml's, so results line up with reference engines
    (f16_to_f32(f32_to_f16(d)), sum[0], sum[1])
}

/// One quantised activation row: per-32 scales, int8 values, per-32 sums of the values.
#[derive(Clone, Copy)]
pub struct XRow<'a> {
    d: &'a [f32],
    q: &'a [i8],
    s: &'a [i32],
    /// per 16 values: their sum (Q2_K's mins)
    s16: &'a [i32],
}

/// Lets parallel tasks write disjoint parts of one output buffer.
#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    /// SAFETY: callers write each index from exactly one task.
    #[inline]
    unsafe fn write(self, i: usize, v: f32) {
        unsafe { *self.0.add(i) = v }
    }
}

mod kernels {
    use super::{read_f16, Q8_0_BYTES, QK8_0};

    /// Dot products of one Q8_0 weight row with `N` quantised activation rows.
    #[inline]
    pub fn q8_row_scalar<const N: usize>(w: &[u8], xs: [(&[f32], &[i8]); N]) -> [f32; N] {
        let mut out = [0f32; N];
        for (b, blk) in w.chunks_exact(Q8_0_BYTES).enumerate() {
            let dw = read_f16(blk);
            let wq = &blk[2..];
            for (o, (scales, quants)) in out.iter_mut().zip(xs.iter()) {
                let xq = &quants[b * QK8_0..(b + 1) * QK8_0];
                let mut acc = 0i32;
                for (a, c) in wq.iter().zip(xq) {
                    acc += (*a as i8 as i32) * (*c as i32);
                }
                *o += dw * scales[b] * acc as f32;
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q8_row_avx2<const N: usize>(w: &[u8], xs: [(&[f32], &[i8]); N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); N];
        for (b, blk) in w.chunks_exact(Q8_0_BYTES).enumerate() {
            // pull weights in ~8 blocks (4 cache lines) ahead; may run past the row, which is harmless
            _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(8 * Q8_0_BYTES) as *const i8);
            let dw = read_f16(blk);
            let wv = unsafe { _mm256_loadu_si256(blk.as_ptr().add(2) as *const __m256i) };
            // maddubs wants unsigned x signed: use |w| and move w's sign onto x
            let w_abs = _mm256_sign_epi8(wv, wv);
            for (a, (scales, quants)) in acc.iter_mut().zip(xs.iter()) {
                let xv = unsafe { _mm256_loadu_si256(quants.as_ptr().add(b * QK8_0) as *const __m256i) };
                let x_signed = _mm256_sign_epi8(xv, wv);
                let p16 = _mm256_maddubs_epi16(w_abs, x_signed);
                let p32 = _mm256_madd_epi16(p16, ones);
                *a = _mm256_fmadd_ps(_mm256_set1_ps(dw * scales[b]), _mm256_cvtepi32_ps(p32), *a);
            }
        }
        let mut out = [0f32; N];
        for (o, a) in out.iter_mut().zip(acc) {
            let hi = _mm256_extractf128_ps(a, 1);
            let s = _mm_add_ps(_mm256_castps256_ps128(a), hi);
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            *o = _mm_cvtss_f32(s);
        }
        out
    }

    // ---- Q2_0: 64-value blocks of 2-bit codes worth (code - 1) * d ----

    /// Each byte of Q2_0 codes as its four codes, one per byte (code j of the byte in byte j).
    const Q2_0_SPREAD: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut b = 0;
        while b < 256 {
            t[b] = (b as u32 & 3) | ((b as u32 >> 2 & 3) << 8) | ((b as u32 >> 4 & 3) << 16) | ((b as u32 >> 6 & 3) << 24);
            b += 1;
        }
        t
    };

    /// 32 codes (half a block, from 8 bytes) as 32 bytes of 0..=3.
    #[inline]
    fn q2_0_codes(bytes: &[u8]) -> [u32; 8] {
        std::array::from_fn(|i| Q2_0_SPREAD[bytes[i] as usize])
    }

    /// Dot products of one Q2_0 weight row with `N` quantised activation rows: per activation block of 32,
    /// d_w * d_x * (sum(code * x) - sum(x)), the sum of x being the block's `s`.
    pub fn q2_0_row_scalar<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        let mut out = [0f32; N];
        for (b, blk) in w.chunks_exact(18).enumerate() {
            let d = read_f16(blk);
            for h in 0..2 {
                let codes = q2_0_codes(&blk[2 + 8 * h..10 + 8 * h]);
                let codes: &[u8; 32] = unsafe { &*(codes.as_ptr() as *const [u8; 32]) };
                let k = 2 * b + h;
                for (o, x) in out.iter_mut().zip(xs.iter()) {
                    let q = &x.q[k * 32..(k + 1) * 32];
                    let isum: i32 = codes.iter().zip(q).map(|(&c, &v)| c as i32 * v as i32).sum();
                    *o += d * x.d[k] * (isum - x.s[k]) as f32;
                }
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q2_0_row_avx2<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); N];
        let mut corr = [0f32; N];
        for (b, blk) in w.chunks_exact(18).enumerate() {
            _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(8 * 18) as *const i8);
            let d = read_f16(blk);
            for h in 0..2 {
                let codes = q2_0_codes(&blk[2 + 8 * h..10 + 8 * h]);
                let wv = unsafe { _mm256_loadu_si256(codes.as_ptr() as *const __m256i) };
                let k = 2 * b + h;
                for ((a, c), x) in acc.iter_mut().zip(corr.iter_mut()).zip(xs.iter()) {
                    let xv = unsafe { _mm256_loadu_si256(x.q.as_ptr().add(k * 32) as *const __m256i) };
                    // codes are 0..=3, unsigned: maddubs takes them as they are
                    let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), ones);
                    let s = d * x.d[k];
                    *a = _mm256_fmadd_ps(_mm256_set1_ps(s), _mm256_cvtepi32_ps(p32), *a);
                    *c += s * x.s[k] as f32;
                }
            }
        }
        let mut out = [0f32; N];
        for ((o, a), c) in out.iter_mut().zip(acc).zip(corr) {
            let hi = _mm256_extractf128_ps(a, 1);
            let s = _mm_add_ps(_mm256_castps256_ps128(a), hi);
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            *o = _mm_cvtss_f32(s) - c;
        }
        out
    }

    // ---- K-quants: 256-value super-blocks; activation blocks of 32 line up with their sub-blocks ----

    pub const Q2K_BYTES: usize = 84; // 16 bytes of 4-bit scale | 4-bit min, 64 bytes of 2-bit values, f16 d, f16 dmin
    pub const Q3K_BYTES: usize = 110; // 32 bytes high bits, 64 bytes low 2-bit pairs, 12 bytes of 6-bit scales, f16 d
    pub const Q4K_BYTES: usize = 144; // f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles
    pub const Q5K_BYTES: usize = 176; // f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 32 bytes high bits, 128 bytes of nibbles
    pub const Q6K_BYTES: usize = 210; // 128 bytes low nibbles, 64 bytes high 2-bit pairs, 16 int8 scales, f16 d

    /// The 16 sub-block scales of a Q3_K block (one per 16 values), 6 bits each packed into 12 bytes,
    /// centred to -32..31: low nibbles in bytes 0-7, the top 2 bits in bytes 8-11.
    #[inline]
    pub fn q3k_scales(s: &[u8]) -> [i8; 16] {
        let mut out = [0i8; 16];
        for (j, o) in out.iter_mut().enumerate() {
            let lo = if j < 8 { s[j] & 0x0f } else { s[j - 8] >> 4 };
            let hi = (s[8 + (j & 3)] >> (2 * (j / 4))) & 3;
            *o = (lo | (hi << 4)) as i8 - 32;
        }
        out
    }

    /// `q3k_scales` four at a time: 32-bit words of low nibbles and their top 2 bits (as ggml unpacks them).
    #[inline]
    pub fn q3k_scales_fast(s: &[u8]) -> [i8; 16] {
        let w = |i: usize| u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
        let (a0, a1, a2) = (w(0), w(1), w(2));
        let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
        let v = [
            (a0 & k2) | ((a2 & k1) << 4),
            (a1 & k2) | (((a2 >> 2) & k1) << 4),
            ((a0 >> 4) & k2) | (((a2 >> 4) & k1) << 4),
            ((a1 >> 4) & k2) | (((a2 >> 6) & k1) << 4),
        ];
        let mut out = [0i8; 16];
        for (o, b) in out.chunks_exact_mut(4).zip(v) {
            for (oi, bi) in o.iter_mut().zip(b.to_le_bytes()) {
                *oi = bi as i8 - 32;
            }
        }
        out
    }

    /// Value `l` (0..32) of group `j` (0..4) in 128-value half `half` of a Q3_K block, as -4..3:
    /// two low bits from qs, and 4 subtracted unless the high bit is set.
    #[inline]
    pub fn q3k_value(q: &[u8], hm: &[u8], half: usize, j: usize, l: usize) -> i32 {
        ((q[l] >> (2 * j)) & 3) as i32 - if (hm[l] >> (4 * half + j)) & 1 != 0 { 0 } else { 4 }
    }

    pub fn dequant_q3k(row: &[u8], out: &mut [f32]) {
        for (blk, y) in row.chunks_exact(Q3K_BYTES).zip(out.chunks_exact_mut(256)) {
            let d = read_f16(&blk[108..]);
            let (hm, sc) = (&blk[..32], q3k_scales(&blk[96..108]));
            for half in 0..2 {
                let q = &blk[32 + 32 * half..64 + 32 * half];
                for j in 0..4 {
                    for l in 0..32 {
                        y[128 * half + 32 * j + l] = d * sc[8 * half + 2 * j + l / 16] as f32 * q3k_value(q, hm, half, j, l) as f32;
                    }
                }
            }
        }
    }

    pub fn dequant_q5k(row: &[u8], out: &mut [f32]) {
        for (blk, y) in row.chunks_exact(Q5K_BYTES).zip(out.chunks_exact_mut(256)) {
            let (d, dmin) = (read_f16(blk), read_f16(&blk[2..]));
            let (sc, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..]);
            for j2 in 0..4 {
                let (s1, m1) = q4k_scale_min(2 * j2, sc);
                let (s2, m2) = q4k_scale_min(2 * j2 + 1, sc);
                let q = &qs[32 * j2..32 * j2 + 32];
                for l in 0..32 {
                    let (h1, h2) = ((qh[l] >> (2 * j2)) & 1, (qh[l] >> (2 * j2 + 1)) & 1);
                    y[64 * j2 + l] = d * s1 as f32 * ((q[l] & 0x0f) | (h1 << 4)) as f32 - dmin * m1 as f32;
                    y[64 * j2 + 32 + l] = d * s2 as f32 * ((q[l] >> 4) | (h2 << 4)) as f32 - dmin * m2 as f32;
                }
            }
        }
    }

    /// Q2_K (ggml's dequantize_row_q2_K): per 128 values, 32 bytes hold four 2-bit planes; plane j (shift 2j) gives
    /// values 32j..32j+31, the first 16 from bytes 0..16 and the next 16 from bytes 16..32, each 16 with its own
    /// scale byte (low nibble: scale, high: min): value = d * scale * q - dmin * min.
    pub fn dequant_q2k(row: &[u8], out: &mut [f32]) {
        for (blk, y) in row.chunks_exact(Q2K_BYTES).zip(out.chunks_exact_mut(256)) {
            let (sc, qs) = (&blk[..16], &blk[16..80]);
            let (d, dmin) = (read_f16(&blk[80..]), read_f16(&blk[82..]));
            for n in 0..2 {
                let q = &qs[32 * n..32 * n + 32];
                for j in 0..4 {
                    for h in 0..2 {
                        let s = sc[8 * n + 2 * j + h];
                        let (dl, ml) = (d * (s & 0x0f) as f32, dmin * (s >> 4) as f32);
                        for l in 0..16 {
                            y[128 * n + 32 * j + 16 * h + l] = dl * ((q[16 * h + l] >> (2 * j)) & 3) as f32 - ml;
                        }
                    }
                }
            }
        }
    }

    pub fn q2k_row_scalar<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        let mut out = [0f32; N];
        for (sb, blk) in w.chunks_exact(Q2K_BYTES).enumerate() {
            let (sc, qs) = (&blk[..16], &blk[16..80]);
            let (d, dmin) = (read_f16(&blk[80..]), read_f16(&blk[82..]));
            for n in 0..2 {
                let q = &qs[32 * n..32 * n + 32];
                for j in 0..4 {
                    // activation block of 32: values 128n + 32j .. +32, two sub-blocks of 16
                    let xb = sb * 8 + 4 * n + j;
                    let (s0, s1) = (sc[8 * n + 2 * j], sc[8 * n + 2 * j + 1]);
                    for (o, x) in out.iter_mut().zip(xs.iter()) {
                        let xq = &x.q[xb * QK8_0..(xb + 1) * QK8_0];
                        let (mut a, mut b, mut sa, mut sbs) = (0i32, 0i32, 0i32, 0i32);
                        for l in 0..16 {
                            a += ((q[l] >> (2 * j)) & 3) as i32 * xq[l] as i32;
                            b += ((q[16 + l] >> (2 * j)) & 3) as i32 * xq[16 + l] as i32;
                            sa += xq[l] as i32;
                            sbs += xq[16 + l] as i32;
                        }
                        let dots = (s0 & 0x0f) as f32 * a as f32 + (s1 & 0x0f) as f32 * b as f32;
                        let mins = (s0 >> 4) as f32 * sa as f32 + (s1 >> 4) as f32 * sbs as f32;
                        *o += x.d[xb] * (d * dots - dmin * mins);
                    }
                }
            }
        }
        out
    }

    pub fn q3k_row_scalar<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        let mut out = [0f32; N];
        for (sb, blk) in w.chunks_exact(Q3K_BYTES).enumerate() {
            let d = read_f16(&blk[108..]);
            let (hm, sc) = (&blk[..32], q3k_scales(&blk[96..108]));
            for half in 0..2 {
                let q = &blk[32 + 32 * half..64 + 32 * half];
                for j in 0..4 {
                    let xb = sb * 8 + 4 * half + j;
                    let (sa, sbv) = (sc[8 * half + 2 * j] as f32, sc[8 * half + 2 * j + 1] as f32);
                    for (o, x) in out.iter_mut().zip(xs.iter()) {
                        let xq = &x.q[xb * QK8_0..(xb + 1) * QK8_0];
                        let (mut a, mut b) = (0i32, 0i32);
                        for l in 0..32 {
                            let p = q3k_value(q, hm, half, j, l) * xq[l] as i32;
                            if l < 16 { a += p } else { b += p }
                        }
                        *o += x.d[xb] * d * (sa * a as f32 + sbv * b as f32);
                    }
                }
            }
        }
        out
    }

    pub fn q5k_row_scalar<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        let mut out = [0f32; N];
        for (sb, blk) in w.chunks_exact(Q5K_BYTES).enumerate() {
            let (d, dmin) = (read_f16(blk), read_f16(&blk[2..]));
            let (sc, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..]);
            for j2 in 0..4 {
                let q = &qs[32 * j2..32 * j2 + 32];
                for half in 0..2 {
                    let (s, m) = q4k_scale_min(2 * j2 + half, sc);
                    let xb = sb * 8 + 2 * j2 + half;
                    for (o, x) in out.iter_mut().zip(xs.iter()) {
                        let xq = &x.q[xb * QK8_0..(xb + 1) * QK8_0];
                        let mut acc = 0i32;
                        for l in 0..32 {
                            let lo = if half == 0 { q[l] & 0x0f } else { q[l] >> 4 };
                            let v = lo | (((qh[l] >> (2 * j2 + half)) & 1) << 4);
                            acc += v as i32 * xq[l] as i32;
                        }
                        *o += x.d[xb] * (d * s as f32 * acc as f32 - dmin * m as f32 * x.s[xb] as f32);
                    }
                }
            }
        }
        out
    }

    /// All 8 (scale, min) pairs of a Q4_K / Q5_K block at once (`q4k_scale_min` for j = 0..8), with
    /// 32-bit word operations as ggml unpacks them.
    #[inline]
    pub fn q4k_scales_mins(s: &[u8]) -> ([u8; 8], [u8; 8]) {
        let w = |i: usize| u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
        let (u0, u1, u2) = (w(0), w(1), w(2));
        let (k1, k2, k3) = (0x3f3f_3f3fu32, 0x0f0f_0f0fu32, 0x0303_0303u32);
        let sc_hi = (u2 & k2) | (((u0 >> 6) & k3) << 4);
        let mn_hi = ((u2 >> 4) & k2) | (((u1 >> 6) & k3) << 4);
        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        sc[..4].copy_from_slice(&(u0 & k1).to_le_bytes());
        sc[4..].copy_from_slice(&sc_hi.to_le_bytes());
        mn[..4].copy_from_slice(&(u1 & k1).to_le_bytes());
        mn[4..].copy_from_slice(&mn_hi.to_le_bytes());
        (sc, mn)
    }

    /// Scale and min of Q4_K sub-block `j` (0..8), 6 bits each, packed into 12 bytes.
    #[inline]
    pub fn q4k_scale_min(j: usize, s: &[u8]) -> (u8, u8) {
        if j < 4 {
            (s[j] & 63, s[j + 4] & 63)
        } else {
            ((s[j + 4] & 0x0f) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
        }
    }

    /// Value `l` (0..32) of group `g` (0..4) in one 128-value half of a Q6_K block, as -32..31.
    #[inline]
    pub fn q6k_value(ql: &[u8], qh: &[u8], g: usize, l: usize) -> i32 {
        let lo = match g {
            0 => ql[l] & 0x0f,
            1 => ql[l + 32] & 0x0f,
            2 => ql[l] >> 4,
            _ => ql[l + 32] >> 4,
        };
        let hi = (qh[l] >> (2 * g)) & 3;
        (lo | (hi << 4)) as i32 - 32
    }

    pub fn dequant_q4k(row: &[u8], out: &mut [f32]) {
        for (blk, y) in row.chunks_exact(Q4K_BYTES).zip(out.chunks_exact_mut(256)) {
            let (d, dmin) = (read_f16(blk), read_f16(&blk[2..]));
            let (sc, qs) = (&blk[4..16], &blk[16..]);
            for j2 in 0..4 {
                let (s1, m1) = q4k_scale_min(2 * j2, sc);
                let (s2, m2) = q4k_scale_min(2 * j2 + 1, sc);
                let q = &qs[32 * j2..32 * j2 + 32];
                for l in 0..32 {
                    y[64 * j2 + l] = d * s1 as f32 * (q[l] & 0x0f) as f32 - dmin * m1 as f32;
                    y[64 * j2 + 32 + l] = d * s2 as f32 * (q[l] >> 4) as f32 - dmin * m2 as f32;
                }
            }
        }
    }

    pub fn dequant_q6k(row: &[u8], out: &mut [f32]) {
        for (blk, y) in row.chunks_exact(Q6K_BYTES).zip(out.chunks_exact_mut(256)) {
            let d = read_f16(&blk[208..]);
            for half in 0..2 {
                let (ql, qh, sc) = (&blk[64 * half..], &blk[128 + 32 * half..], &blk[192 + 8 * half..]);
                for g in 0..4 {
                    for l in 0..32 {
                        let s = sc[2 * g + l / 16] as i8 as f32;
                        y[128 * half + 32 * g + l] = d * s * q6k_value(ql, qh, g, l) as f32;
                    }
                }
            }
        }
    }

    pub fn q4k_row_scalar<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        let mut out = [0f32; N];
        for (sb, blk) in w.chunks_exact(Q4K_BYTES).enumerate() {
            let (d, dmin) = (read_f16(blk), read_f16(&blk[2..]));
            let (sc, qs) = (&blk[4..16], &blk[16..]);
            for j2 in 0..4 {
                let q = &qs[32 * j2..32 * j2 + 32];
                for half in 0..2 {
                    let (s, m) = q4k_scale_min(2 * j2 + half, sc);
                    let xb = sb * 8 + 2 * j2 + half; // activation block
                    for (o, x) in out.iter_mut().zip(xs.iter()) {
                        let xq = &x.q[xb * QK8_0..(xb + 1) * QK8_0];
                        let mut acc = 0i32;
                        for (wq, xv) in q.iter().zip(xq) {
                            let v = if half == 0 { wq & 0x0f } else { wq >> 4 };
                            acc += v as i32 * *xv as i32;
                        }
                        *o += x.d[xb] * (d * s as f32 * acc as f32 - dmin * m as f32 * x.s[xb] as f32);
                    }
                }
            }
        }
        out
    }

    pub fn q6k_row_scalar<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        let mut out = [0f32; N];
        for (sb, blk) in w.chunks_exact(Q6K_BYTES).enumerate() {
            let d = read_f16(&blk[208..]);
            for half in 0..2 {
                let (ql, qh, sc) = (&blk[64 * half..], &blk[128 + 32 * half..], &blk[192 + 8 * half..]);
                for g in 0..4 {
                    let xb = sb * 8 + 4 * half + g;
                    let (sa, sb_) = (sc[2 * g] as i8 as f32, sc[2 * g + 1] as i8 as f32);
                    for (o, x) in out.iter_mut().zip(xs.iter()) {
                        let xq = &x.q[xb * QK8_0..(xb + 1) * QK8_0];
                        let (mut a, mut b) = (0i32, 0i32);
                        for l in 0..32 {
                            let p = q6k_value(ql, qh, g, l) * xq[l] as i32;
                            if l < 16 { a += p } else { b += p }
                        }
                        *o += x.d[xb] * d * (sa * a as f32 + sb_ * b as f32);
                    }
                }
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(a: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;
        let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q4k_row_avx2<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let nib = _mm256_set1_epi8(0x0f);
        let mut acc = [[_mm256_setzero_ps(); 2]; N];
        let mut mins = [_mm256_setzero_ps(); N];
        for (sb, blk) in w.chunks_exact(Q4K_BYTES).enumerate() {
            _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(2 * Q4K_BYTES) as *const i8);
            let (d, dmin) = (read_f16(blk), read_f16(&blk[2..]));
            let (sc, mn) = q4k_scales_mins(&blk[4..16]);
            unsafe { q4k_mins_avx2(&mut mins, &xs, sb, dmin, mn) };
            for j2 in 0..4 {
                let qv = unsafe { _mm256_loadu_si256(blk.as_ptr().add(16 + 32 * j2) as *const __m256i) };
                let vals = [_mm256_and_si256(qv, nib), _mm256_and_si256(_mm256_srli_epi16(qv, 4), nib)];
                for half in 0..2 {
                    let s16 = _mm256_set1_epi16(sc[2 * j2 + half] as i16);
                    let xb = sb * 8 + 2 * j2 + half;
                    for (a, x) in acc.iter_mut().zip(xs.iter()) {
                        let xv = unsafe { _mm256_loadu_si256(x.q.as_ptr().add(xb * QK8_0) as *const __m256i) };
                        // weights are unsigned 0..15, exactly what maddubs wants; the scale goes in as an integer
                        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(vals[half], xv), s16);
                        a[half] = _mm256_fmadd_ps(_mm256_set1_ps(x.d[xb] * d), _mm256_cvtepi32_ps(p32), a[half]);
                    }
                }
            }
        }
        let mut out = [0f32; N];
        for ((o, a), mn) in out.iter_mut().zip(acc).zip(mins) {
            *o = unsafe { hsum(_mm256_add_ps(a[0], a[1])) - hsum(mn) };
        }
        out
    }

    /// The "min" terms of a Q4_K / Q5_K super-block, all 8 sub-blocks at once: mins[n] += dmin * m * dx * sx.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn q4k_mins_avx2<const N: usize>(mins: &mut [std::arch::x86_64::__m256; N], xs: &[super::XRow; N], sb: usize, dmin: f32, mn: [u8; 8]) {
        use std::arch::x86_64::*;
        let m = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi64x(0, i64::from_le_bytes(mn)))));
        for (acc, x) in mins.iter_mut().zip(xs.iter()) {
            let dx = unsafe { _mm256_loadu_ps(x.d.as_ptr().add(sb * 8)) };
            let sx = _mm256_cvtepi32_ps(unsafe { _mm256_loadu_si256(x.s.as_ptr().add(sb * 8) as *const __m256i) });
            *acc = _mm256_fmadd_ps(m, _mm256_mul_ps(dx, sx), *acc);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q3k_row_avx2<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let m3 = _mm256_set1_epi8(3);
        // two accumulators per row: the fused multiply-adds of neighbouring groups do not wait on each other
        let mut acc = [[_mm256_setzero_ps(); 2]; N];
        for (sb, blk) in w.chunks_exact(Q3K_BYTES).enumerate() {
            _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(2 * Q3K_BYTES) as *const i8);
            let d = read_f16(&blk[108..]);
            let sc = q3k_scales_fast(&blk[96..108]);
            let hm = unsafe { _mm256_loadu_si256(blk.as_ptr() as *const __m256i) };
            for half in 0..2 {
                let q = unsafe { _mm256_loadu_si256(blk.as_ptr().add(32 + 32 * half) as *const __m256i) };
                for j in 0..4 {
                    let g = 4 * half + j;
                    // the two low bits (0..3), and 4 where the high bit is clear: value = low - that. Both
                    // unsigned, as maddubs wants; 16-bit shifts are safe, every byte is masked.
                    let lo = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * j as i32)), m3);
                    let clear = _mm256_andnot_si256(hm, _mm256_set1_epi8(1 << g));
                    let four = _mm256_slli_epi16(_mm256_srl_epi16(clear, _mm_cvtsi32_si128(g as i32)), 2);
                    // the sub-block scales by 16-bit lane: values 0..16 (low 128 bits) and 16..32
                    let s16 = _mm256_set_m128i(_mm_set1_epi16(sc[2 * g + 1] as i16), _mm_set1_epi16(sc[2 * g] as i16));
                    let xb = sb * 8 + g;
                    for (a, x) in acc.iter_mut().zip(xs.iter()) {
                        let xv = unsafe { _mm256_loadu_si256(x.q.as_ptr().add(xb * QK8_0) as *const __m256i) };
                        let p16 = _mm256_sub_epi16(_mm256_maddubs_epi16(lo, xv), _mm256_maddubs_epi16(four, xv));
                        let p32 = _mm256_madd_epi16(p16, s16);
                        a[j & 1] = _mm256_fmadd_ps(_mm256_set1_ps(x.d[xb] * d), _mm256_cvtepi32_ps(p32), a[j & 1]);
                    }
                }
            }
        }
        let mut out = [0f32; N];
        for (o, a) in out.iter_mut().zip(acc) {
            *o = unsafe { hsum(_mm256_add_ps(a[0], a[1])) };
        }
        out
    }

    /// Q2_K with AVX2: per 32 activations, the 2-bit values (unsigned, as maddubs wants) against them with the two
    /// 16-value scales by 16-bit lane; the mins once per super-block, against the activations' per-16 sums (each
    /// times its block's scale), sixteen at a time.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q2k_row_avx2<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let m3 = _mm256_set1_epi8(3);
        let m4 = _mm_set1_epi8(0x0f);
        // which 16-bit lanes take which scale: lanes 0..7 the first 16 values' (byte 2j), 8..15 the second's (2j + 1)
        let pick: [__m256i; 4] = std::array::from_fn(|j| {
            let (a, b) = (2 * j as i8, 2 * j as i8 + 1);
            _mm256_setr_epi8(a, -1, a, -1, a, -1, a, -1, a, -1, a, -1, a, -1, a, -1, b, -1, b, -1, b, -1, b, -1, b, -1, b, -1, b, -1, b, -1)
        });
        let mut acc = [[_mm256_setzero_ps(); 2]; N];
        let mut mins = [_mm256_setzero_ps(); N];
        for (sb, blk) in w.chunks_exact(Q2K_BYTES).enumerate() {
            _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(2 * Q2K_BYTES) as *const i8);
            let (d, dmin) = (read_f16(&blk[80..]), read_f16(&blk[82..]));
            let sc = unsafe { _mm_loadu_si128(blk.as_ptr() as *const __m128i) };
            let scales = _mm_and_si128(sc, m4);
            // mins: 16 bytes to two vectors of 8 floats, against the activations' per-16 sums (times their scale)
            let mn8 = _mm_and_si128(_mm_srli_epi16(sc, 4), m4);
            let mlo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mn8));
            let mhi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(mn8, 8)));
            for (mn, x) in mins.iter_mut().zip(xs.iter()) {
                // per 16 values of this super-block: sum * its block's scale (blocks of 32: two sums each)
                let s16 = unsafe { std::slice::from_raw_parts(x.s16.as_ptr().add(16 * sb), 16) };
                let dx = unsafe { std::slice::from_raw_parts(x.d.as_ptr().add(8 * sb), 8) };
                let dxv = unsafe { _mm256_loadu_ps(dx.as_ptr()) };
                // scales of blocks 0..3 for sums 0..7 and of blocks 4..7 for sums 8..15, each block's twice
                let dlo = _mm256_permutevar8x32_ps(dxv, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
                let dhi = _mm256_permutevar8x32_ps(dxv, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7));
                let slo = _mm256_mul_ps(_mm256_cvtepi32_ps(unsafe { _mm256_loadu_si256(s16.as_ptr() as *const __m256i) }), dlo);
                let shi = _mm256_mul_ps(_mm256_cvtepi32_ps(unsafe { _mm256_loadu_si256(s16.as_ptr().add(8) as *const __m256i) }), dhi);
                let t = _mm256_fmadd_ps(mhi, shi, _mm256_mul_ps(mlo, slo));
                *mn = _mm256_fmadd_ps(_mm256_set1_ps(dmin), t, *mn);
            }
            // the scales of both 128-value halves as 16-bit lanes in both 128-bit halves of a vector
            let sc2 = _mm256_set_m128i(scales, scales);
            for n in 0..2 {
                let q = unsafe { _mm256_loadu_si256(blk.as_ptr().add(16 + 32 * n) as *const __m256i) };
                let half = if n == 0 { sc2 } else { _mm256_set_m128i(_mm_srli_si128(scales, 8), _mm_srli_si128(scales, 8)) };
                for j in 0..4 {
                    let lo = _mm256_and_si256(_mm256_srl_epi16(q, _mm_cvtsi32_si128(2 * j as i32)), m3);
                    let s16 = _mm256_shuffle_epi8(half, pick[j]);
                    let xb = sb * 8 + 4 * n + j;
                    for (a, x) in acc.iter_mut().zip(xs.iter()) {
                        let xv = unsafe { _mm256_loadu_si256(x.q.as_ptr().add(xb * QK8_0) as *const __m256i) };
                        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xv), s16);
                        a[j & 1] = _mm256_fmadd_ps(_mm256_set1_ps(x.d[xb] * d), _mm256_cvtepi32_ps(p32), a[j & 1]);
                    }
                }
            }
        }
        let mut out = [0f32; N];
        for ((o, a), mn) in out.iter_mut().zip(acc).zip(mins) {
            *o = unsafe { hsum(_mm256_add_ps(a[0], a[1])) - hsum(mn) };
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q5k_row_avx2<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let nib = _mm256_set1_epi8(0x0f);
        let one = _mm256_set1_epi8(1);
        let mut acc = [[_mm256_setzero_ps(); 2]; N];
        let mut mins = [_mm256_setzero_ps(); N];
        for (sb, blk) in w.chunks_exact(Q5K_BYTES).enumerate() {
            _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(2 * Q5K_BYTES) as *const i8);
            let (d, dmin) = (read_f16(blk), read_f16(&blk[2..]));
            let (sc, mn) = q4k_scales_mins(&blk[4..16]);
            unsafe { q4k_mins_avx2(&mut mins, &xs, sb, dmin, mn) };
            let qh = unsafe { _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i) };
            for j2 in 0..4 {
                let qv = unsafe { _mm256_loadu_si256(blk.as_ptr().add(48 + 32 * j2) as *const __m256i) };
                // fifth bit of each half, moved to bit 4 (16-bit shifts are safe: masked per byte)
                let h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j2 as i32)), one), 4);
                let h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j2 as i32 + 1)), one), 4);
                let vals = [
                    _mm256_or_si256(_mm256_and_si256(qv, nib), h0),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), nib), h1),
                ];
                for half in 0..2 {
                    let s16 = _mm256_set1_epi16(sc[2 * j2 + half] as i16);
                    let xb = sb * 8 + 2 * j2 + half;
                    for (a, x) in acc.iter_mut().zip(xs.iter()) {
                        let xv = unsafe { _mm256_loadu_si256(x.q.as_ptr().add(xb * QK8_0) as *const __m256i) };
                        // weights are unsigned 0..31, exactly what maddubs wants
                        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(vals[half], xv), s16);
                        a[half] = _mm256_fmadd_ps(_mm256_set1_ps(x.d[xb] * d), _mm256_cvtepi32_ps(p32), a[half]);
                    }
                }
            }
        }
        let mut out = [0f32; N];
        for ((o, a), mn) in out.iter_mut().zip(acc).zip(mins) {
            *o = unsafe { hsum(_mm256_add_ps(a[0], a[1])) - hsum(mn) };
        }
        out
    }

    /// One K-quant weight row against `N` activation rows, with the format's kernel.
    #[inline]
    pub fn kq_row<const N: usize>(ty: crate::gguf::GgmlType, avx2: bool, w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        use crate::gguf::GgmlType as T;
        match (ty, avx2) {
            (T::Q2K, true) => unsafe { q2k_row_avx2(w, xs) },
            (T::Q2K, false) => q2k_row_scalar(w, xs),
            (T::Q3K, true) => unsafe { q3k_row_avx2(w, xs) },
            (T::Q3K, false) => q3k_row_scalar(w, xs),
            (T::Q4K, true) => unsafe { q4k_row_avx2(w, xs) },
            (T::Q4K, false) => q4k_row_scalar(w, xs),
            (T::Q5K, true) => unsafe { q5k_row_avx2(w, xs) },
            (T::Q5K, false) => q5k_row_scalar(w, xs),
            (T::Q6K, true) => unsafe { q6k_row_avx2(w, xs) },
            (T::Q6K, false) => q6k_row_scalar(w, xs),
            _ => unreachable!("not a K-quant: {}", ty.name()),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q6k_row_avx2<const N: usize>(w: &[u8], xs: [super::XRow; N]) -> [f32; N] {
        use std::arch::x86_64::*;
        let ones16 = _mm256_set1_epi16(1);
        let ones8 = _mm256_set1_epi8(1);
        let nib = _mm256_set1_epi8(0x0f);
        let two = _mm256_set1_epi8(3);
        let mut acc = [_mm256_setzero_ps(); N];
        for (sb, blk) in w.chunks_exact(Q6K_BYTES).enumerate() {
            _mm_prefetch::<_MM_HINT_T0>(blk.as_ptr().wrapping_add(2 * Q6K_BYTES) as *const i8);
            let d = read_f16(&blk[208..]);
            for half in 0..2 {
                let p = blk.as_ptr();
                let ql0 = unsafe { _mm256_loadu_si256(p.add(64 * half) as *const __m256i) };
                let ql1 = unsafe { _mm256_loadu_si256(p.add(64 * half + 32) as *const __m256i) };
                let qh = unsafe { _mm256_loadu_si256(p.add(128 + 32 * half) as *const __m256i) };
                // 2 high bits of each group, moved to bits 4-5 (16-bit shifts are safe: every byte is masked)
                let h0 = _mm256_slli_epi16(_mm256_and_si256(qh, two), 4);
                let h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), two), 4);
                let h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), two), 4);
                let h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), two), 4);
                // unsigned 0..63 values; the -32 offset is applied through the activation sums below
                let groups = [
                    _mm256_or_si256(_mm256_and_si256(ql0, nib), h0),
                    _mm256_or_si256(_mm256_and_si256(ql1, nib), h1),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), nib), h2),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), nib), h3),
                ];
                let sc = &blk[192 + 8 * half..];
                for (g, gv) in groups.iter().enumerate() {
                    let xb = sb * 8 + 4 * half + g;
                    let (sa, sbv) = (sc[2 * g] as i8 as f32, sc[2 * g + 1] as i8 as f32);
                    for (a, x) in acc.iter_mut().zip(xs.iter()) {
                        let xv = unsafe { _mm256_loadu_si256(x.q.as_ptr().add(xb * QK8_0) as *const __m256i) };
                        let qx = _mm256_madd_epi16(_mm256_maddubs_epi16(*gv, xv), ones16);
                        let sx = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, xv), ones16);
                        // lanes 0-3 cover values 0..16 (scale a), lanes 4-7 values 16..32 (scale b)
                        let p32 = _mm256_sub_epi32(qx, _mm256_slli_epi32(sx, 5));
                        let f = x.d[xb] * d;
                        let scale = _mm256_setr_ps(f * sa, f * sa, f * sa, f * sa, f * sbv, f * sbv, f * sbv, f * sbv);
                        *a = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(p32), *a);
                    }
                }
            }
        }
        let mut out = [0f32; N];
        for (o, a) in out.iter_mut().zip(acc) {
            *o = unsafe { hsum(a) };
        }
        out
    }
}

/// f32 dot product written so LLVM keeps 8 independent lanes (vectorises cleanly).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// GHOST_INFER_EXACT=1: skip activation quantisation (slow; for checking accuracy).
pub fn exact_mode() -> bool {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXACT.get_or_init(|| std::env::var_os("GHOST_INFER_EXACT").is_some())
}

pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVX2.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// IQ4_NL's 16 levels (ggml's kvalues_iq4nl).
const IQ4NL_LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// One row of Q2_0: 64-value blocks of an f16 scale and 16 bytes of 2-bit codes, value j in bits 2 * (j % 4)
/// of byte j / 4, worth (code - 1) * d (ggml's dequantize_row_q2_0).
fn dequant_q2_0(row: &[u8], out: &mut [f32]) {
    for (blk, o) in row.chunks_exact(18).zip(out.chunks_exact_mut(64)) {
        let d = read_f16(blk);
        for (j, v) in o.iter_mut().enumerate() {
            let q = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
            *v = (q as f32 - 1.0) * d;
        }
    }
}

/// Base-3 digit `n` of a PTQ1_0 (and TQ1_0) byte: the byte holds the digits as a fixed-point fraction, so
/// shifting it n places (times 3^n, mod 256) brings digit n to the top, read off as (b * 3) >> 8.
#[inline]
pub fn trit(byte: u8, n: u32) -> u8 {
    let b = byte.wrapping_mul(3u8.pow(n));
    ((b as u16 * 3) >> 8) as u8
}

/// One row of PTQ1_0 (PrismML's llama.cpp fork, dequantize_row_ptq1_0): per 128 values, 24 bytes of five
/// digits (values 0..80: byte v % 16, digit v / 16; values 80..120: byte 16 + (v - 80) % 8, digit (v - 80) / 8),
/// 2 bytes of four (values 120..128: byte (v - 120) % 2, digit (v - 120) / 2), then the f16 d.
fn dequant_ptq1_0(row: &[u8], out: &mut [f32]) {
    for (blk, o) in row.chunks_exact(28).zip(out.chunks_exact_mut(128)) {
        let d = read_f16(&blk[26..]);
        for (v, x) in o.iter_mut().enumerate() {
            let (byte, n) = match v {
                0..80 => (blk[v % 16], v / 16),
                80..120 => (blk[16 + (v - 80) % 8], (v - 80) / 8),
                _ => (blk[24 + (v - 120) % 2], (v - 120) / 2),
            };
            *x = (trit(byte, n as u32) as f32 - 1.0) * d;
        }
    }
}

/// One row of a 32-value-block format (or BF16) as f32. In each block, value j comes from the low nibble
/// of byte j and value j + 16 from its high nibble; Q5 formats keep the fifth bits in a 32-bit mask.
fn dequant_small(ty: GgmlType, row: &[u8], out: &mut [f32]) {
    if ty == GgmlType::Bf16 {
        for (o, b) in out.iter_mut().zip(row.chunks_exact(2)) {
            *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        }
        return;
    }
    let bytes = ty.block().unwrap().1;
    for (blk, o) in row.chunks_exact(bytes).zip(out.chunks_exact_mut(32)) {
        let d = read_f16(blk);
        let (min, qh, qs) = match ty {
            GgmlType::Q4_0 | GgmlType::Iq4Nl => (0.0, 0, &blk[2..18]),
            GgmlType::Q4_1 => (read_f16(&blk[2..]), 0, &blk[4..20]),
            GgmlType::Q5_0 => (0.0, u32::from_le_bytes(blk[2..6].try_into().unwrap()), &blk[6..22]),
            _ => (read_f16(&blk[2..]), u32::from_le_bytes(blk[4..8].try_into().unwrap()), &blk[8..24]), // Q5_1
        };
        for (j, &q) in qs.iter().enumerate() {
            let (lo, hi) = ((q & 0x0f) as u32, (q >> 4) as u32);
            let (a, b) = match ty {
                GgmlType::Iq4Nl => (IQ4NL_LEVELS[lo as usize] as f32 * d, IQ4NL_LEVELS[hi as usize] as f32 * d),
                GgmlType::Q4_0 => ((lo as f32 - 8.0) * d, (hi as f32 - 8.0) * d),
                GgmlType::Q4_1 => (lo as f32 * d + min, hi as f32 * d + min),
                _ => {
                    let (lo, hi) = (lo | ((qh >> j) & 1) << 4, hi | ((qh >> (j + 16)) & 1) << 4);
                    if ty == GgmlType::Q5_0 { ((lo as f32 - 16.0) * d, (hi as f32 - 16.0) * d) } else { (lo as f32 * d + min, hi as f32 * d + min) }
                }
            };
            o[j] = a;
            o[j + 16] = b;
        }
    }
}

impl<'a> Matrix<'a> {
    fn row_bytes(&self) -> usize {
        let (per_block, bytes) = self.ty.block().expect("unsupported weight type");
        self.cols / per_block * bytes
    }

    fn row(&self, r: usize) -> &'a [u8] {
        let n = self.row_bytes();
        &self.data[r * n..(r + 1) * n]
    }

    /// Copies one row out as f32 (used for the token embedding lookup).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let row = self.row(r);
        match self.ty {
            GgmlType::F32 => {
                for (o, b) in out.iter_mut().zip(row.chunks_exact(4)) {
                    *o = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
            GgmlType::F16 => {
                for (o, b) in out.iter_mut().zip(row.chunks_exact(2)) {
                    *o = read_f16(b);
                }
            }
            GgmlType::Q8_0 => {
                for (blk, o) in row.chunks_exact(Q8_0_BYTES).zip(out.chunks_exact_mut(QK8_0)) {
                    let d = read_f16(blk);
                    for (v, q) in o.iter_mut().zip(&blk[2..]) {
                        *v = d * (*q as i8 as f32);
                    }
                }
            }
            GgmlType::Q2K => kernels::dequant_q2k(row, out),
            GgmlType::Q3K => kernels::dequant_q3k(row, out),
            GgmlType::Q4K => kernels::dequant_q4k(row, out),
            GgmlType::Q5K => kernels::dequant_q5k(row, out),
            GgmlType::Q6K => kernels::dequant_q6k(row, out),
            GgmlType::Q2_0 => dequant_q2_0(row, out),
            GgmlType::Ptq1_0 => dequant_ptq1_0(row, out),
            GgmlType::Nvfp4 => crate::iquant::dequant_nvfp4(row, out),
            ty if ty.is_iquant() => crate::iquant::dequant(ty, row, out),
            ty if ty.dequant_only() => dequant_small(ty, row, out),
            _ => panic!("unsupported weight type {}", self.ty.name()),
        }
    }

    /// Calls `emit(b, W[r] · x[b])` for every input `b` of the batch.
    #[inline]
    fn row_dots(&self, r: usize, x: &[f32], xq: &QuantizedBatch, n: usize, avx2: bool, mut emit: impl FnMut(usize, f32)) {
        let w = self.row(r);
        match self.ty {
            ty if (ty == GgmlType::Q8_0 || ty.is_kquant()) && exact_mode() => {
                // reference path: dequantised weights against unrounded f32 activations
                let mut wf = vec![0f32; self.cols];
                self.row_f32(r, &mut wf);
                for b in 0..n {
                    emit(b, dot_f32(&wf, &x[b * self.cols..(b + 1) * self.cols]));
                }
            }
            GgmlType::Q8_0 => {
                debug_assert_eq!(xq.n, n);
                let mut b = 0;
                // four inputs at a time share each weight load
                while b + 4 <= n {
                    let xs = [xq.row(b), xq.row(b + 1), xq.row(b + 2), xq.row(b + 3)];
                    let d = if avx2 { unsafe { kernels::q8_row_avx2(w, xs) } } else { kernels::q8_row_scalar(w, xs) };
                    for (i, v) in d.into_iter().enumerate() {
                        emit(b + i, v);
                    }
                    b += 4;
                }
                while b < n {
                    let xs = [xq.row(b)];
                    let d = if avx2 { unsafe { kernels::q8_row_avx2(w, xs) } } else { kernels::q8_row_scalar(w, xs) };
                    emit(b, d[0]);
                    b += 1;
                }
            }
            ty if ty.is_kquant() => {
                debug_assert_eq!(xq.n, n);
                let mut b = 0;
                while b + 4 <= n {
                    let xs = [xq.row3(b), xq.row3(b + 1), xq.row3(b + 2), xq.row3(b + 3)];
                    for (i, v) in kernels::kq_row(ty, avx2, w, xs).into_iter().enumerate() {
                        emit(b + i, v);
                    }
                    b += 4;
                }
                while b < n {
                    emit(b, kernels::kq_row(ty, avx2, w, [xq.row3(b)])[0]);
                    b += 1;
                }
            }
            ty if crate::iquant::has_dot(ty) && !exact_mode() => {
                debug_assert_eq!(xq.n, n);
                let dot = |xs| if avx2 { unsafe { crate::iquant::row_dot_avx2(ty, w, xs) } } else { crate::iquant::row_dot_scalar(ty, w, xs) };
                let mut b = 0;
                while b + 4 <= n {
                    for (i, v) in dot([xq.row(b), xq.row(b + 1), xq.row(b + 2), xq.row(b + 3)]).into_iter().enumerate() {
                        emit(b + i, v);
                    }
                    b += 4;
                }
                while b < n {
                    let one = if avx2 { unsafe { crate::iquant::row_dot_avx2(ty, w, [xq.row(b)]) } } else { crate::iquant::row_dot_scalar(ty, w, [xq.row(b)]) };
                    emit(b, one[0]);
                    b += 1;
                }
            }
            GgmlType::Q2_0 if !exact_mode() => {
                debug_assert_eq!(xq.n, n);
                let dot = |xs| if avx2 { unsafe { kernels::q2_0_row_avx2(w, xs) } } else { kernels::q2_0_row_scalar(w, xs) };
                let mut b = 0;
                while b + 4 <= n {
                    for (i, v) in dot([xq.row3(b), xq.row3(b + 1), xq.row3(b + 2), xq.row3(b + 3)]).into_iter().enumerate() {
                        emit(b + i, v);
                    }
                    b += 4;
                }
                while b < n {
                    let one = if avx2 { unsafe { kernels::q2_0_row_avx2(w, [xq.row3(b)]) } } else { kernels::q2_0_row_scalar(w, [xq.row3(b)]) };
                    emit(b, one[0]);
                    b += 1;
                }
            }
            ty if ty == GgmlType::F32 || ty == GgmlType::F16 || ty.dequant_only() => {
                let mut wf = vec![0f32; self.cols];
                self.row_f32(r, &mut wf);
                for b in 0..n {
                    emit(b, dot_f32(&wf, &x[b * self.cols..(b + 1) * self.cols]));
                }
            }
            _ => panic!("unsupported weight type {}", self.ty.name()),
        }
    }

    /// `out[b * rows + r] = W[r] · x[b]` for every row `r` and every input `b`.
    /// `x` holds the inputs as f32 (`n × cols`); `xq` is the same batch quantised (used for Q8_0 weights).
    pub fn matmul(&self, x: &[f32], xq: &QuantizedBatch, out: &mut [f32]) {
        matmul_many(&mut [(self, out)], x, xq);
    }
}

fn rows_per_task(total_rows: usize) -> usize {
    // enough tasks to balance across threads, but not so many that scheduling dominates
    (total_rows / (rayon::current_num_threads() * 4)).clamp(4, 256).next_multiple_of(4)
}

/// Several matrices that share the same input (e.g. Q, K and V) in one parallel pass.
pub fn matmul_many(jobs: &mut [(&Matrix, &mut [f32])], x: &[f32], xq: &QuantizedBatch) {
    let avx2 = has_avx2();
    let n = x.len() / jobs[0].0.cols;
    let step = rows_per_task(jobs.iter().map(|j| j.0.rows).sum());
    let targets: Vec<(Matrix, SendPtr)> = jobs
        .iter_mut()
        .map(|(m, out)| {
            debug_assert_eq!(out.len(), n * m.rows);
            (**m, SendPtr(out.as_mut_ptr()))
        })
        .collect();
    let tasks: Vec<(usize, usize, usize)> = targets
        .iter()
        .enumerate()
        .flat_map(|(j, (m, _))| (0..m.rows).step_by(step).map(move |r0| (j, r0, (r0 + step).min(m.rows))))
        .collect();
    tasks.par_iter().for_each(|&(j, r0, r1)| {
        let (m, out) = &targets[j];
        for r in r0..r1 {
            // SAFETY: each (matrix, row) belongs to exactly one task
            m.row_dots(r, x, xq, n, avx2, |b, v| unsafe { out.write(b * m.rows + r, v) });
        }
    });
}

/// Raw pointers that parallel tasks write disjoint parts through.
#[derive(Clone, Copy)]
struct Raw<T>(*mut T);
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

impl<T> Raw<T> {
    /// SAFETY: as `pointer::add`; callers write each element from one task only.
    #[inline]
    unsafe fn at(self, i: usize) -> *mut T {
        unsafe { self.0.add(i) }
    }
}

/// Scratch for `experts_one`.
#[derive(Default)]
pub struct ExpertScratch {
    xq: QuantizedBatch,
    h: Vec<f32>,
    hq: QuantizedBatch,
}

/// Row r of `m` dotted with one quantised activation row (`x` the same row unquantised).
#[inline]
fn dot1(m: &Matrix, r: usize, x: XRow, xf: &[f32], avx2: bool) -> f32 {
    match m.ty {
        ty if ty.is_kquant() => kernels::kq_row(ty, avx2, m.row(r), [x])[0],
        GgmlType::Q8_0 if avx2 => unsafe { kernels::q8_row_avx2(m.row(r), [(x.d, x.q)])[0] },
        GgmlType::Q8_0 => kernels::q8_row_scalar(m.row(r), [(x.d, x.q)])[0],
        ty if crate::iquant::has_dot(ty) && avx2 => unsafe { crate::iquant::row_dot1_avx2(ty, m.row(r), x.d, x.q) },
        ty if crate::iquant::has_dot(ty) => crate::iquant::row_dot_scalar(ty, m.row(r), [(x.d, x.q)])[0],
        _ => {
            let mut wf = vec![0f32; m.cols];
            m.row_f32(r, &mut wf);
            dot_f32(&wf, xf)
        }
    }
}

/// One token through several experts on the CPU: `acc += Σ w · down(silu(gate · x) * (up · x))` over
/// `experts` (gate, up, down, weight). Two passes on the spinning pool: every expert's gate and up rows
/// split evenly across the threads (each quantises the 32-row blocks of activations it produced), then
/// every output row, which sums all the experts' downs for it.
pub fn experts_one(experts: &[(Matrix, Matrix, Matrix, f32)], x: &[f32], acc: &mut [f32], sc: &mut ExpertScratch) {
    let avx2 = has_avx2();
    let (dim, hidden, k) = (x.len(), experts[0].0.rows, experts.len());
    sc.xq.quantize(x, dim);
    sc.h.resize(k * hidden, 0.0);
    sc.hq.shape(k, hidden);
    let pool = crate::pool::pool();
    // Rows go out in small chunks to whichever thread asks next (an atomic counter), not in equal shares: a
    // thread slowed by something else on its core (an upload, the driver, the other hyper-thread) then takes
    // fewer, instead of the whole pass waiting for it. Each row's arithmetic is the same either way.
    const GU_CHUNK: usize = 48;
    const DOWN_CHUNK: usize = 128;
    {
        let (xq, rows) = (&sc.xq, k * hidden);
        let h = Raw(sc.h.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(&|_, _| loop {
            let r0 = next.fetch_add(GU_CHUNK, std::sync::atomic::Ordering::Relaxed);
            if r0 >= rows {
                break;
            }
            for u in r0..(r0 + GU_CHUNK).min(rows) {
                let (e, r) = (u / hidden, u % hidden);
                let (gate, up, _, _) = &experts[e];
                let g = dot1(gate, r, xq.row3(0), x, avx2);
                let v = dot1(up, r, xq.row3(0), x, avx2);
                // SAFETY: row u of h belongs to the chunk's thread only
                unsafe { *h.at(u) = g / (1.0 + (-g).exp()) * v };
            }
        });
        // the hidden activations quantised here (a microsecond), in 32-value blocks as before
        let mut blocks = Vec::with_capacity(sc.h.len() / QK8_0);
        for (hv, q) in sc.h.chunks_exact(QK8_0).zip(sc.hq.quants.chunks_exact_mut(QK8_0)) {
            blocks.push(quantize_block(hv, q));
        }
        for (u, b) in blocks.into_iter().enumerate() {
            sc.hq.set_block(u, b);
        }
    }
    {
        let (hq, hf) = (&sc.hq, &sc.h);
        let out = Raw(acc.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(&|_, _| loop {
            let r0 = next.fetch_add(DOWN_CHUNK, std::sync::atomic::Ordering::Relaxed);
            if r0 >= dim {
                break;
            }
            for r in r0..(r0 + DOWN_CHUNK).min(dim) {
                let mut v = 0f32;
                for (e, (_, _, down, w)) in experts.iter().enumerate() {
                    v += w * dot1(down, r, hq.row3(e), &hf[e * hidden..(e + 1) * hidden], avx2);
                }
                // SAFETY: output row r belongs to the chunk's thread only
                unsafe { *out.at(r) += v };
            }
        });
    }
}

/// One expert of Inkling 2's: fused [gate; up] rows, down, its router weight, and the scales of its two outputs.
pub struct SituExpert<'a> {
    pub gate_up: Matrix<'a>,
    pub down: Matrix<'a>,
    pub w: f32,
    pub gu_scale: f32,
    pub down_scale: f32,
}

/// One token through several SITU experts on the CPU (Inkling 2):
/// `acc += Σ w · ds · down(β tanh(g/β) σ(g) · λ tanh(u/λ))`, g and u the halves of `gs · gate_up · x`.
/// The two passes of `experts_one` on the spinning pool.
pub fn experts_situ(experts: &[SituExpert], x: &[f32], acc: &mut [f32], sc: &mut ExpertScratch, beta: f32, lb: f32) {
    let avx2 = has_avx2();
    let (dim, hidden, k) = (x.len(), experts[0].down.cols, experts.len());
    sc.xq.quantize(x, dim);
    sc.h.resize(k * hidden, 0.0);
    sc.hq.shape(k, hidden);
    let pool = crate::pool::pool();
    const GU_CHUNK: usize = 48;
    const DOWN_CHUNK: usize = 64;
    {
        let (xq, rows) = (&sc.xq, k * hidden);
        let h = Raw(sc.h.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(&|_, _| loop {
            let r0 = next.fetch_add(GU_CHUNK, std::sync::atomic::Ordering::Relaxed);
            if r0 >= rows {
                break;
            }
            for u in r0..(r0 + GU_CHUNK).min(rows) {
                let (e, r) = (u / hidden, u % hidden);
                let ex = &experts[e];
                let g = dot1(&ex.gate_up, r, xq.row3(0), x, avx2) * ex.gu_scale;
                let v = dot1(&ex.gate_up, hidden + r, xq.row3(0), x, avx2) * ex.gu_scale;
                // SAFETY: row u of h belongs to the chunk's thread only
                unsafe { *h.at(u) = beta * (g / beta).tanh() / (1.0 + (-g).exp()) * lb * (v / lb).tanh() };
            }
        });
        let mut blocks = Vec::with_capacity(sc.h.len() / QK8_0);
        for (hv, q) in sc.h.chunks_exact(QK8_0).zip(sc.hq.quants.chunks_exact_mut(QK8_0)) {
            blocks.push(quantize_block(hv, q));
        }
        for (u, b) in blocks.into_iter().enumerate() {
            sc.hq.set_block(u, b);
        }
    }
    {
        let (hq, hf) = (&sc.hq, &sc.h);
        let out = Raw(acc.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        pool.run(&|_, _| loop {
            let r0 = next.fetch_add(DOWN_CHUNK, std::sync::atomic::Ordering::Relaxed);
            if r0 >= dim {
                break;
            }
            for r in r0..(r0 + DOWN_CHUNK).min(dim) {
                let mut v = 0f32;
                for (e, ex) in experts.iter().enumerate() {
                    v += ex.w * ex.down_scale * dot1(&ex.down, r, hq.row3(e), &hf[e * hidden..(e + 1) * hidden], avx2);
                }
                // SAFETY: output row r belongs to the chunk's thread only
                unsafe { *out.at(r) += v };
            }
        });
    }
}
/// Activation rows one decoded weight row serves at a time in the prompt-batch experts.
const GROUP: usize = 8;

/// Row r of `m` dotted with up to 8 activation rows at once, the weights decoded once for all of them; each
/// result is the one dot1 gives.
fn dots_upto4(m: &Matrix, r: usize, xs: &[XRow], xf: &[&[f32]], avx2: bool, out: &mut [f32]) {
    macro_rules! n {
        ($n:literal) => {{
            let a: [XRow; $n] = std::array::from_fn(|i| xs[i]);
            let v: [f32; $n] = match m.ty {
                ty if ty.is_kquant() => kernels::kq_row(ty, avx2, m.row(r), a),
                ty if crate::iquant::has_dot(ty) && avx2 => unsafe { crate::iquant::row_dot_avx2(ty, m.row(r), a.map(|x| (x.d, x.q))) },
                _ => std::array::from_fn(|i| dot1(m, r, xs[i], xf[i], avx2)),
            };
            out[..$n].copy_from_slice(&v);
        }};
    }
    match xs.len() {
        1 => out[0] = dot1(m, r, xs[0], xf[0], avx2),
        2 => n!(2),
        3 => n!(3),
        4 => n!(4),
        5 => n!(5),
        6 => n!(6),
        7 => n!(7),
        _ => n!(8),
    }
}

/// `experts_situ` for several tokens at once (a prompt batch): `picks[t]` token t's experts in pick order, `xs`
/// the tokens' rows (dim each), `acc` their sums. Every expert some token picked is read from memory once for
/// all the tokens that picked it (its rows stay in cache across them); each token gets experts_situ's
/// arithmetic in its order, so the same result to the bit.
/// Time in experts_situ_batch (ns): setup, gate_up, quantising h, down; and its calls and pairs.
pub static BATCH_PROF: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

pub fn experts_situ_batch(picks: &[Vec<SituExpert>], xs: &[f32], acc: &mut [f32], sc: &mut ExpertScratch, beta: f32, lb: f32) {
    let avx2 = has_avx2();
    let tp = std::time::Instant::now();
    let bp = |i: usize, t: &std::time::Instant| BATCH_PROF[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let nt = picks.len();
    if nt == 0 {
        return;
    }
    let dim = xs.len() / nt;
    // the distinct experts (by their weights' address), each with its (token, pick) pairs; a pair's h row
    let mut keys: Vec<usize> = Vec::new();
    let mut pairs_of: Vec<Vec<usize>> = Vec::new();
    let mut pair_src: Vec<(usize, usize)> = Vec::new();
    let mut pair_at: Vec<Vec<usize>> = Vec::with_capacity(nt);
    for (t, list) in picks.iter().enumerate() {
        let mut at = Vec::with_capacity(list.len());
        for (j, ex) in list.iter().enumerate() {
            let key = ex.gate_up.data.as_ptr() as usize;
            let u = match keys.iter().position(|&k| k == key) {
                Some(u) => u,
                None => {
                    keys.push(key);
                    pairs_of.push(Vec::new());
                    keys.len() - 1
                }
            };
            pairs_of[u].push(pair_src.len());
            at.push(pair_src.len());
            pair_src.push((t, j));
        }
        pair_at.push(at);
    }
    let np = pair_src.len();
    if np == 0 {
        return;
    }
    let hidden = picks.iter().find_map(|l| l.first()).unwrap().down.cols;
    sc.xq.quantize(xs, dim);
    sc.h.resize(np * hidden, 0.0);
    sc.hq.shape(np, hidden);
    let pool = crate::pool::pool();
    const GU_CHUNK: usize = 48;
    const DOWN_CHUNK: usize = 64;
    bp(0, &tp);
    BATCH_PROF[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    BATCH_PROF[5].fetch_add(np as u64, std::sync::atomic::Ordering::Relaxed);
    let tp = std::time::Instant::now();
    {
        let (xq, chunks) = (&sc.xq, hidden.div_ceil(GU_CHUNK));
        let items = keys.len() * chunks;
        let h = Raw(sc.h.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (pairs_of, pair_src) = (&pairs_of, &pair_src);
        pool.run(&|_, _| loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= items {
                break;
            }
            let (u, r0) = (i / chunks, (i % chunks) * GU_CHUNK);
            let (t0, j0) = pair_src[pairs_of[u][0]];
            let (gate_up, gu_scale) = (&picks[t0][j0].gate_up, picks[t0][j0].gu_scale);
            let (mut gs, mut vs) = ([0f32; GROUP], [0f32; GROUP]);
            // the activation rows of the expert's pairs, 4 to a group
            let groups: Vec<(&[usize], Vec<XRow>, Vec<&[f32]>)> = pairs_of[u]
                .chunks(GROUP)
                .map(|g| (g, g.iter().map(|&p| xq.row3(pair_src[p].0)).collect(), g.iter().map(|&p| &xs[pair_src[p].0 * dim..(pair_src[p].0 + 1) * dim]).collect()))
                .collect();
            for r in r0..(r0 + GU_CHUNK).min(hidden) {
                for (group, rows, xf) in &groups {
                    dots_upto4(gate_up, r, rows, xf, avx2, &mut gs);
                    dots_upto4(gate_up, hidden + r, rows, xf, avx2, &mut vs);
                    for (i, &p) in group.iter().enumerate() {
                        let (g, v) = (gs[i] * gu_scale, vs[i] * gu_scale);
                        // SAFETY: element (p, r) belongs to this work item only
                        unsafe { *h.at(p * hidden + r) = beta * (g / beta).tanh() / (1.0 + (-g).exp()) * lb * (v / lb).tanh() };
                    }
                }
            }
        });
        bp(1, &tp);
        let tp = std::time::Instant::now();
        let mut blocks = Vec::with_capacity(sc.h.len() / QK8_0);
        for (hv, q) in sc.h.chunks_exact(QK8_0).zip(sc.hq.quants.chunks_exact_mut(QK8_0)) {
            blocks.push(quantize_block(hv, q));
        }
        for (u, b) in blocks.into_iter().enumerate() {
            sc.hq.set_block(u, b);
        }
        bp(2, &tp);
    }
    let tp = std::time::Instant::now();
    {
        let (hq, hf) = (&sc.hq, &sc.h);
        let out = Raw(acc.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (pair_at, pairs_of, pair_src) = (&pair_at, &pairs_of, &pair_src);
        pool.run(&|_, _| loop {
            let r0 = next.fetch_add(DOWN_CHUNK, std::sync::atomic::Ordering::Relaxed);
            if r0 >= dim {
                break;
            }
            let mut dv = vec![0f32; np];
            let mut four = [0f32; GROUP];
            // per distinct expert: its down matrix and its pairs' h rows, 4 to a group
            let groups: Vec<(&Matrix, Vec<(&[usize], Vec<XRow>, Vec<&[f32]>)>)> = pairs_of
                .iter()
                .map(|list| {
                    let (t0, j0) = pair_src[list[0]];
                    (&picks[t0][j0].down, list.chunks(GROUP).map(|g| (g, g.iter().map(|&p| hq.row3(p)).collect(), g.iter().map(|&p| &hf[p * hidden..(p + 1) * hidden]).collect())).collect())
                })
                .collect();
            for r in r0..(r0 + DOWN_CHUNK).min(dim) {
                for (down, gs) in &groups {
                    for (group, rows, xf) in gs {
                        dots_upto4(down, r, rows, xf, avx2, &mut four);
                        for (i, &p) in group.iter().enumerate() {
                            dv[p] = four[i];
                        }
                    }
                }
                for (t, list) in picks.iter().enumerate() {
                    let mut v = 0f32;
                    for (j, ex) in list.iter().enumerate() {
                        v += ex.w * ex.down_scale * dv[pair_at[t][j]];
                    }
                    // SAFETY: output row r of every token belongs to this chunk's thread only
                    unsafe { *out.at(t * dim + r) += v };
                }
            }
        });
    }    bp(3, &tp);
}

/// SwiGLU front half in one pass: `h[b * rows + r] = silu(gate[r] · x[b]) * (up[r] · x[b])`.
pub fn gate_up_silu(gate: &Matrix, up: &Matrix, x: &[f32], xq: &QuantizedBatch, h: &mut [f32]) {
    let avx2 = has_avx2();
    let n = x.len() / gate.cols;
    let rows = gate.rows;
    debug_assert_eq!(h.len(), n * rows);
    let step = rows_per_task(rows * 2);
    let out = SendPtr(h.as_mut_ptr());
    (0..rows.div_ceil(step)).into_par_iter().for_each_init(Vec::new, |g_vals, task| {
        let (r0, r1) = (task * step, ((task + 1) * step).min(rows));
        g_vals.resize(n, 0f32);
        for r in r0..r1 {
            gate.row_dots(r, x, xq, n, avx2, |b, v| g_vals[b] = v);
            up.row_dots(r, x, xq, n, avx2, |b, u| {
                let g = g_vals[b];
                // SAFETY: row r of every batch entry belongs to this task only
                unsafe { out.write(b * rows + r, g / (1.0 + (-g).exp()) * u) };
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip() {
        for v in [0.0f32, 1.0, -2.5, 0.000061035156, 65504.0, 3.1415927, 1e-7] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {back}");
        }
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
    }

    /// Every five-digit (and four-digit) group packed as PrismML's quantize_row_ptq1_0_ref packs it reads back.
    #[test]
    fn ptq1_0_trits_round_trip() {
        for code in 0..243u32 {
            let digits: Vec<u8> = (0..5).map(|n| (code / 3u32.pow(4 - n) % 3) as u8).collect();
            let byte = ((code * 256 + 242) / 243) as u8;
            for (n, &dg) in digits.iter().enumerate() {
                assert_eq!(trit(byte, n as u32), dg, "code {code} digit {n}");
            }
        }
        for code in 0..81u32 {
            let digits: Vec<u8> = (0..4).map(|n| (code / 3u32.pow(3 - n) % 3) as u8).collect();
            let byte = ((code * 3 * 256 + 242) / 243) as u8;
            for (n, &dg) in digits.iter().enumerate() {
                assert_eq!(trit(byte, n as u32), dg, "code {code} digit {n}");
            }
        }
    }

    #[test]
    fn q4k_scale_unpackings_agree() {
        let mut s = [0u8; 12];
        for seed in 0..200u32 {
            for (i, b) in s.iter_mut().enumerate() {
                *b = (seed.wrapping_mul(2654435761).rotate_left(i as u32 * 5) >> 9) as u8;
            }
            let (sc, mn) = kernels::q4k_scales_mins(&s);
            for j in 0..8 {
                assert_eq!(kernels::q4k_scale_min(j, &s), (sc[j], mn[j]), "sub-block {j}");
            }
        }
    }

    #[test]
    fn q3k_scale_unpackings_agree() {
        let mut s = [0u8; 12];
        for seed in 0..200u32 {
            for (i, b) in s.iter_mut().enumerate() {
                *b = (seed.wrapping_mul(2654435761).rotate_left(i as u32 * 3) >> 7) as u8;
            }
            assert_eq!(kernels::q3k_scales(&s), kernels::q3k_scales_fast(&s));
        }
    }

    #[test]
    fn kquant_kernels_agree_with_dequantised_reference() {
        let (rows, cols, n) = (3, 512, 5);
        let mut seed = 0x2545_f491u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        let x: Vec<f32> = (0..n * cols).map(|i| ((i * 37 % 97) as f32 - 48.0) * 0.03).collect();
        let mut xq = QuantizedBatch::default();
        xq.quantize(&x, cols);
        // activations exactly as the integer kernels see them
        let xd: Vec<f32> = (0..n * cols).map(|i| xq.quants[i] as f32 * xq.scales[i / QK8_0]).collect();

        for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
            let (per, bytes) = ty.block().unwrap();
            let mut data: Vec<u8> = (0..rows * cols / per * bytes).map(|_| rnd()).collect();
            for blk in data.chunks_exact_mut(bytes) {
                // keep the f16 super-block scales finite and modest
                let h = f32_to_f16(0.01).to_le_bytes();
                match ty {
                    GgmlType::Q4K | GgmlType::Q5K => {
                        blk[0..2].copy_from_slice(&h);
                        blk[2..4].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                    }
                    GgmlType::Q2K => {
                        blk[80..82].copy_from_slice(&h);
                        blk[82..84].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                    }
                    GgmlType::Q3K => blk[108..110].copy_from_slice(&h),
                    _ => blk[208..210].copy_from_slice(&h),
                }
            }
            let m = Matrix { data: &data, ty, rows, cols };
            let mut out = vec![0f32; n * rows];
            m.matmul(&x, &xq, &mut out);
            let mut wf = vec![0f32; cols];
            for r in 0..rows {
                m.row_f32(r, &mut wf);
                let scalar = kernels::kq_row(ty, false, m.row(r), [xq.row3(0)]);
                for b in 0..n {
                    let reference = dot_f32(&wf, &xd[b * cols..(b + 1) * cols]);
                    let got = out[b * rows + r];
                    let tol = 1e-3 * wf.iter().map(|v| v.abs()).sum::<f32>();
                    assert!((got - reference).abs() < tol, "{} r{r} b{b}: kernel {got} vs reference {reference}", ty.name());
                    if b == 0 {
                        assert!((got - scalar[0]).abs() < tol, "{} r{r}: simd {got} vs scalar {}", ty.name(), scalar[0]);
                    }
                }
            }
        }
    }

    /// One expert of a 35B-A3B (gate, up 512 x 2048 Q3_K, down 2048 x 512 Q4_K) through experts_one: from cache
    /// (the same expert again and again) and from RAM (a different one of 96 each time, ~140 MB).
    /// cargo test --release expert_cpu_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn expert_cpu_speed() {
        let (dim, hidden, n) = (2048usize, 512usize, 96usize);
        let mut seed = 0x2545_f491u32;
        let mut make = |ty: GgmlType, rows: usize, cols: usize| -> Vec<u8> {
            let (per, bytes) = ty.block().unwrap();
            let mut d: Vec<u8> = (0..rows * cols / per * bytes)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as u8
                })
                .collect();
            for blk in d.chunks_exact_mut(bytes) {
                match ty {
                    GgmlType::Q4K => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
                        blk[2..4].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                    }
                    GgmlType::Q2K => {
                        blk[80..82].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
                        blk[82..84].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                    }
                    _ => blk[108..110].copy_from_slice(&f32_to_f16(0.01).to_le_bytes()),
                }
            }
            d
        };
        // GHOST_TEST_GATE=q2k: Qwen4's Q2_K gate and up
        let gty = if std::env::var("GHOST_TEST_GATE").is_ok_and(|v| v == "q2k") { GgmlType::Q2K } else { GgmlType::Q3K };
        let store: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..n).map(|_| (make(gty, hidden, dim), make(gty, hidden, dim), make(GgmlType::Q4K, dim, hidden))).collect();
        let ex = |i: usize| (Matrix { data: &store[i].0, ty: gty, rows: hidden, cols: dim }, Matrix { data: &store[i].1, ty: gty, rows: hidden, cols: dim }, Matrix { data: &store[i].2, ty: GgmlType::Q4K, rows: dim, cols: hidden }, 0.5f32);
        let x: Vec<f32> = (0..dim).map(|i| ((i * 37 % 97) as f32 - 48.0) * 0.03).collect();
        let mut acc = vec![0f32; dim];
        let mut sc = ExpertScratch::default();
        let pool = crate::pool::pool();
        {
            // the pool on pure arithmetic: each thread the same work, so the wall time stays flat if it scales
            let mut ts: Vec<f64> = (0..300)
                .map(|_| {
                    let t = std::time::Instant::now();
                    pool.run(&|i, _| {
                        let mut v = i as f32 + 1.0;
                        for _ in 0..40_000 {
                            v = std::hint::black_box(v * 1.000001 + 0.5);
                        }
                        std::hint::black_box(v);
                    });
                    t.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            ts.sort_by(f64::total_cmp);
            eprintln!("pool, same arithmetic per thread: {:.0} us", ts[150]);
            // per-thread time inside one expert call, through the per-row dots on the thread's own rows
            let e0 = ex(0);
            let mut xq0 = QuantizedBatch::default();
            xq0.quantize(&x, dim);
            let per: Vec<std::sync::atomic::AtomicU64> = (0..64).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            for _ in 0..300 {
                pool.run(&|i, nn| {
                    let t = std::time::Instant::now();
                    for r in hidden * i / nn..hidden * (i + 1) / nn {
                        std::hint::black_box(dot1(&e0.0, r, xq0.row3(0), &x, has_avx2()));
                        std::hint::black_box(dot1(&e0.1, r, xq0.row3(0), &x, has_avx2()));
                    }
                    per[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                });
            }
            let v: Vec<String> = (0..rayon::current_num_threads()).map(|i| format!("{:.0}", per[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 300.0 / 1e3)).collect();
            eprintln!("gate/up pass per thread (us): {}", v.join(" "));
        }
        let t = std::time::Instant::now();
        for _ in 0..2000 {
            pool.run(&|_, _| {});
        }
        eprintln!("empty pool run: {:.1} us ({} threads)", t.elapsed().as_secs_f64() * 1e6 / 2000.0, rayon::current_num_threads());
        let t = std::time::Instant::now();
        let es1 = vec![ex(0)];
        let mut xq = QuantizedBatch::default();
        xq.quantize(&x, dim);
        for _ in 0..400 {
            for r in 0..hidden {
                std::hint::black_box(dot1(&es1[0].0, r, xq.row3(0), &x, has_avx2()));
            }
        }
        eprintln!("one Q3_K 2048-wide row dot, one thread: {:.3} us", t.elapsed().as_secs_f64() * 1e6 / 400.0 / hidden as f64);
        let mut hq = QuantizedBatch::default();
        hq.quantize(&x[..hidden], hidden);
        let t = std::time::Instant::now();
        for _ in 0..100 {
            for r in 0..dim {
                std::hint::black_box(dot1(&es1[0].2, r, hq.row3(0), &x[..hidden], has_avx2()));
            }
        }
        eprintln!("one Q4_K 512-wide row dot, one thread: {:.3} us", t.elapsed().as_secs_f64() * 1e6 / 100.0 / dim as f64);
        for k in [1usize, 2] {
            for (name, hot) in [("hot", true), ("from RAM", false)] {
                // the median of 2000 calls (single calls are noisy: clocks, other programs)
                let mut times: Vec<f64> = (0..2000)
                    .map(|r| {
                        let es: Vec<_> = (0..k).map(|j| ex(if hot { j } else { (r * k + j) % n })).collect();
                        let t = std::time::Instant::now();
                        experts_one(&es, &x, &mut acc, &mut sc);
                        t.elapsed().as_secs_f64() * 1e6
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                let us = times[times.len() / 2];
                let mb = k as f64 * (store[0].0.len() * 2 + store[0].2.len()) as f64 / 1e6;
                eprintln!("{k} expert(s) {name}: {us:.0} us per call, {:.1} GB/s", mb * 1e3 / us);
            }
        }
    }

    /// cargo test --release dispatch -- --ignored --nocapture
    #[test]
    #[ignore]
    fn dispatch_cost() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap();
        pool.install(|| {
            for round in 0..3 {
                let t = std::time::Instant::now();
                let iters = 5000;
                for _ in 0..iters {
                    (0..6).into_par_iter().for_each(|i| {
                        std::hint::black_box(i);
                    });
                }
                println!("round {round}: {:.1} us per parallel dispatch", t.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
        });
    }

    /// cargo test --release matvec_bandwidth -- --ignored --nocapture
    #[test]
    #[ignore]
    fn matvec_bandwidth() {
        for (rows, cols) in [(576usize, 576usize), (1536, 576), (576, 1536), (49152, 576), (245_760, 576)] {
            let data = test_matrix(rows, cols);
            let m = Matrix { data: &data, ty: GgmlType::Q8_0, rows, cols };
            let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 * 0.1).collect();
            let mut xq = QuantizedBatch::default();
            xq.quantize(&x, cols);
            let mut out = vec![0f32; rows];
            for threads in [1usize, 6] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| {
                    let reps = (200_000_000 / data.len()).max(3);
                    m.matmul(&x, &xq, &mut out);
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        m.matmul(&x, &xq, &mut out);
                    }
                    let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                    println!("{rows:>6}x{cols:<5} {threads} thr: {us:>8.1} us  {:>6.1} GB/s (in cache if < 16 MB: {:.1} MB)", data.len() as f64 / us / 1e3, data.len() as f64 / 1e6);
                });
            }
        }
    }

    fn test_matrix(rows: usize, cols: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for r in 0..rows {
            for blk in 0..cols / QK8_0 {
                data.extend_from_slice(&f32_to_f16(0.01 * (1 + (r + blk) % 7) as f32).to_le_bytes());
                for c in 0..QK8_0 {
                    data.push((((r * 31 + blk * 7 + c * 13) % 255) as i32 - 127) as i8 as u8);
                }
            }
        }
        data
    }

    #[test]
    fn q8_matmul_matches_f32_reference_and_scalar() {
        let (rows, cols, n) = (37, 96, 7); // odd sizes: exercises the 4-wide and leftover paths
        let data = test_matrix(rows, cols);
        let m = Matrix { data: &data, ty: GgmlType::Q8_0, rows, cols };
        let x: Vec<f32> = (0..n * cols).map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.02).collect();
        let mut xq = QuantizedBatch::default();
        xq.quantize(&x, cols);
        let mut out = vec![0f32; n * rows];
        m.matmul(&x, &xq, &mut out);

        let mut wf = vec![0f32; cols];
        for r in 0..rows {
            m.row_f32(r, &mut wf);
            for b in 0..n {
                let exact = dot_f32(&wf, &x[b * cols..(b + 1) * cols]);
                let got = out[b * rows + r];
                let scalar = kernels::q8_row_scalar(m.row(r), [xq.row(b)])[0];
                assert!((got - scalar).abs() < 1e-3 * scalar.abs().max(1.0), "r{r} b{b}: simd {got} vs scalar {scalar}");
                // activation quantisation error scales with the size of the terms, not the (cancelling) sum
                let magnitude: f32 = wf.iter().zip(&x[b * cols..(b + 1) * cols]).map(|(a, c)| (a * c).abs()).sum();
                assert!((got - exact).abs() < 0.01 * magnitude, "r{r} b{b}: {got} vs exact {exact} (terms {magnitude})");
            }
        }
    }
}
