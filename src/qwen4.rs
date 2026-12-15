//! Qwen4 (GGUF architecture "qwen4exp"): Qwen3.5's layers (Gated DeltaNet three times, then gated attention,
//! each with a mixture of experts) with two new parts, after llama.cpp's src/models/qwen4exp.cpp:
//!
//! - Hyper-connections: the residual is `hc` streams of the model's width (4 x 2048), each a copy of the
//!   embedding at the start. In place of the norm before each attention and feed-forward, a mixer norms every
//!   stream on its own, gates it with a low-rank projection of all of them and takes the mean: that is the
//!   block's input. The block's output goes back into every stream with that stream's own weight,
//!   2 * sigmoid(inject). The output head mixes the streams the same way, with no other norm.
//! - PLE, an n-gram table (per_layer_token_embd, 20B values): in one DeltaNet layer each token gathers 16 rows
//!   of 128, hashed from it and the one or two tokens before it, and adds a gated value and a dilated causal
//!   convolution of it to the streams.
//!
//! Its attention layers are Qwen Sparse Attention (QSA): a small indexer scores the blocks of `kpool` (4) tokens
//! that end at or before a token (each block by one pooled key), and the token attends to the best `top_k / kpool`
//! (512) blocks plus its own unfinished block. Up to `top_k` tokens that is every token: dense attention.

use crate::gguf::{Gguf, Value};
use crate::quant::{dot_f32, Matrix, QuantizedBatch};

/// Hyper-connection sizes.
#[derive(Debug, Clone, Copy)]
pub struct Hc {
    /// residual streams
    pub count: usize,
    /// the mixer's low-rank width
    pub low_rank: usize,
}

/// The n-gram table's settings (one PLE layer).
#[derive(Debug, Clone)]
pub struct Ple {
    pub layer: usize,
    /// orders 2 ..= ngram
    pub ngram: usize,
    pub per_gram: usize,
    /// width of one table row
    pub head_dim: usize,
    /// per position in the n-gram window: the hash's multiplier
    pub mult: Vec<u64>,
    /// per head: its rows' first index and how many
    pub offsets: Vec<u64>,
    pub vocab: Vec<u64>,
    /// a window stops at this token (and a missing one reads as it)
    pub eos: u32,
    pub kernel: usize,
}

impl Ple {
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.per_gram
    }

    /// positions of convolution history (taps back by `ngram` each)
    pub fn hist(&self) -> usize {
        (self.kernel - 1) * self.ngram
    }

    /// floats of state: the convolution's history over `width` channels, then the last ngram - 1 tokens
    pub fn state_len(&self, width: usize) -> usize {
        self.hist() * width + self.ngram - 1
    }
}

fn arr_u64(g: &Gguf, key: &str) -> Result<Vec<u64>, String> {
    match g.get(key) {
        Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().ok_or_else(|| format!("{key}: not integers"))).collect(),
        _ => Err(format!("missing {key}")),
    }
}

/// The hyper-connection and PLE settings of a qwen4exp file.
pub fn config(g: &Gguf, arch: &str, n_layers: usize) -> Result<(Hc, Option<Ple>), String> {
    let u = |k: &str| g.get(&format!("{arch}.{k}")).and_then(Value::as_u64).map(|v| v as usize);
    let hc = Hc { count: u("hyper_connection.count").ok_or("missing hyper_connection.count")?, low_rank: u("hyper_connection.low_rank").ok_or("missing hyper_connection.low_rank")? };
    if hc.count < 2 || hc.low_rank == 0 {
        return Err(format!("hyper-connections of {} streams and rank {} are not supported", hc.count, hc.low_rank));
    }
    let layers = match g.get(&format!("{arch}.ple.layers")) {
        Some(_) => arr_u64(g, &format!("{arch}.ple.layers"))?,
        None => Vec::new(),
    };
    let ple = match layers[..] {
        [] => None,
        [layer] => {
            let p = Ple {
                layer: layer as usize,
                ngram: u("ple.ngram_size").ok_or("missing ple.ngram_size")?,
                per_gram: u("ple.heads_per_ngram").ok_or("missing ple.heads_per_ngram")?,
                head_dim: u("embedding_length_per_layer_input").ok_or("missing embedding_length_per_layer_input")?,
                mult: arr_u64(g, &format!("{arch}.ple.layer_multipliers"))?,
                offsets: arr_u64(g, &format!("{arch}.ple.head_offsets"))?,
                vocab: arr_u64(g, &format!("{arch}.ple.head_vocab_sizes"))?,
                eos: u("ple.eos_token_id").ok_or("missing ple.eos_token_id")? as u32,
                kernel: u("ple.conv_kernel").ok_or("missing ple.conv_kernel")?,
            };
            if p.ngram < 2 || p.mult.len() < p.ngram || p.offsets.len() < p.heads() || p.vocab.len() < p.heads() || p.kernel == 0 || p.layer >= n_layers {
                return Err("the PLE settings do not fit together".into());
            }
            Some(p)
        }
        _ => return Err("more than one PLE layer is not supported".into()),
    };
    Ok((hc, ple))
}

/// One mixer: before a block (with `inject`: the weights its output goes back with) or before the head.
pub struct HcMix<'a> {
    /// per stream, the norm's weights (hc x dim)
    pub norm: Vec<f32>,
    /// hc * dim -> low rank (then hc inject rows, before a block)
    pub down: Matrix<'a>,
    /// low rank -> hc * dim gates
    pub up: Matrix<'a>,
    pub inject: bool,
}

/// Scratch of the mixers and the PLE layer.
#[derive(Default)]
pub struct HcScratch {
    xn: Vec<f32>,
    xq: QuantizedBatch,
    li: Vec<f32>,
    lo: Vec<f32>,
    gate: Vec<f32>,
    emb: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    norm: Vec<f32>,
}

fn rms_norm_into(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ms = dot_f32(x, x) / x.len() as f32;
    let scale = 1.0 / (ms + eps).sqrt();
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * scale * g;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl<'a> HcMix<'a> {
    pub fn load(g: &'a Gguf, norm: &str, down: &str, up: &str, inject: bool, hc: &Hc, dim: usize) -> Result<HcMix<'a>, String> {
        let m = HcMix { norm: crate::model::vector_of(g, norm)?, down: crate::model::matrix_of(g, down)?, up: crate::model::matrix_of(g, up)?, inject };
        let wide = hc.count * dim;
        let rows = hc.low_rank + if inject { hc.count } else { 0 };
        if m.norm.len() != wide || m.down.cols != wide || m.down.rows != rows || m.up.cols != hc.low_rank || m.up.rows != wide {
            return Err(format!("{down}: hyper-connection shapes do not match {} streams of {dim}, rank {}", hc.count, hc.low_rank));
        }
        Ok(m)
    }

    /// The streams of `n` tokens (`xhc`, n x hc x dim) mixed into the block's input (`out`, n x dim); `inj`
    /// gets each token's hc scatter weights' logits (n x hc) when the mixer has them.
    pub fn mix(&self, xhc: &[f32], n: usize, hc: &Hc, dim: usize, eps: f32, out: &mut [f32], inj: &mut [f32], sc: &mut HcScratch) {
        let (k, wide, lr) = (hc.count, hc.count * dim, hc.low_rank);
        sc.xn.resize(n * wide, 0.0);
        // each stream normed on its own, with its own weights
        for (i, (o, x)) in sc.xn.chunks_exact_mut(dim).zip(xhc[..n * wide].chunks_exact(dim)).enumerate() {
            let s = i % k;
            rms_norm_into(o, x, &self.norm[s * dim..(s + 1) * dim], eps);
        }
        sc.xq.quantize(&sc.xn, wide);
        let rows = self.down.rows;
        sc.li.resize(n * rows, 0.0);
        self.down.matmul(&sc.xn, &sc.xq, &mut sc.li);
        sc.lo.resize(n * lr, 0.0);
        for b in 0..n {
            let row = &sc.li[b * rows..(b + 1) * rows];
            for (o, &v) in sc.lo[b * lr..(b + 1) * lr].iter_mut().zip(&row[..lr]) {
                let v = v / k as f32;
                *o = v * sigmoid(v);
            }
            if self.inject {
                for (o, &v) in inj[b * k..(b + 1) * k].iter_mut().zip(&row[lr..lr + k]) {
                    *o = v / k as f32;
                }
            }
        }
        sc.xq.quantize(&sc.lo, lr);
        sc.gate.resize(n * wide, 0.0);
        self.up.matmul(&sc.lo, &sc.xq, &mut sc.gate);
        for b in 0..n {
            let o = &mut out[b * dim..(b + 1) * dim];
            o.fill(0.0);
            for s in 0..k {
                let at = b * wide + s * dim;
                for ((ov, &x), &gt) in o.iter_mut().zip(&sc.xn[at..at + dim]).zip(&sc.gate[at..at + dim]) {
                    *ov += x * sigmoid(gt);
                }
            }
            for ov in o.iter_mut() {
                *ov /= k as f32;
            }
        }
    }
}

/// A block's output (`y`, n x dim) back into every stream: stream s of token b gains 2 * sigmoid(inj[b][s]) * y[b].
pub fn combine(xhc: &mut [f32], y: &[f32], inj: &[f32], n: usize, hc: &Hc, dim: usize) {
    let k = hc.count;
    for b in 0..n {
        for s in 0..k {
            let w = 2.0 * sigmoid(inj[b * k + s]);
            let at = (b * k + s) * dim;
            for (x, &v) in xhc[at..at + dim].iter_mut().zip(&y[b * dim..(b + 1) * dim]) {
                *x += w * v;
            }
        }
    }
}

/// The PLE layer's weights.
pub struct PleLayer<'a> {
    /// gathered rows (heads x head_dim) -> hc * dim keys, and -> dim values
    pub key: Matrix<'a>,
    pub value: Matrix<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// per channel (hc * dim), `kernel` taps, oldest first
    pub conv: Vec<f32>,
}

impl<'a> PleLayer<'a> {
    pub fn load(g: &'a Gguf, l: usize, p: &Ple, hc: &Hc, dim: usize) -> Result<PleLayer<'a>, String> {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let layer = PleLayer {
            key: crate::model::matrix_of(g, &n("ple_key"))?,
            value: crate::model::matrix_of(g, &n("ple_value"))?,
            norm_key: crate::model::vector_of(g, &n("ple_norm_key"))?,
            norm_query: crate::model::vector_of(g, &n("ple_norm_query"))?,
            norm_conv: crate::model::vector_of(g, &n("ple_norm_conv"))?,
            conv: crate::model::vector_of(g, &n("ple_conv1d"))?,
        };
        let (wide, emb) = (hc.count * dim, p.heads() * p.head_dim);
        if layer.key.cols != emb || layer.key.rows != wide || layer.value.cols != emb || layer.value.rows != dim || layer.norm_key.len() != wide || layer.norm_query.len() != wide || layer.norm_conv.len() != wide || layer.conv.len() != wide * p.kernel {
            return Err(format!("layer {l}: PLE tensor shapes do not match"));
        }
        Ok(layer)
    }

    /// Adds the layer's n-gram embedding to the streams of `tokens` (at the session's position: `state` holds the
    /// convolution's history and the tokens before them, and is moved on past them).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(&self, table: &Matrix, p: &Ple, xhc: &mut [f32], tokens: &[u32], state: &mut [f32], hc: &Hc, dim: usize, eps: f32, sc: &mut HcScratch) {
        let (n, k, wide) = (tokens.len(), hc.count, hc.count * dim);
        let heads = p.heads();
        let width = heads * p.head_dim;
        let (hist, prev_n) = (p.hist(), p.ngram - 1);
        let (conv_hist, prev) = state.split_at_mut(hist * wide);
        // the tokens before each one: earlier in the batch, or kept from before it (stored as id + 1; 0: none)
        let before = |b: usize, back: usize| -> Option<u32> {
            if back <= b {
                Some(tokens[b - back])
            } else {
                let i = prev_n - (back - b); // prev is oldest first
                let v = prev[i];
                (v > 0.0).then(|| v as u32 - 1)
            }
        };
        sc.emb.resize(n * width, 0.0);
        for b in 0..n {
            let mut ctx = vec![tokens[b] as u64; p.ngram];
            let mut cut = false;
            for (s, c) in ctx.iter_mut().enumerate().skip(1) {
                let t = if cut { None } else { before(b, s) };
                cut = cut || t.is_none_or(|t| t == p.eos);
                *c = if cut { p.eos as u64 } else { t.unwrap() as u64 };
            }
            for order in 2..=p.ngram {
                let mut mixed = ctx[0].wrapping_mul(p.mult[0]);
                for j in 1..order {
                    mixed ^= ctx[j].wrapping_mul(p.mult[j]);
                }
                for gi in 0..p.per_gram {
                    let h = (order - 2) * p.per_gram + gi;
                    let row = (mixed % p.vocab[h] + p.offsets[h]) as usize;
                    table.row_f32(row, &mut sc.emb[b * width + h * p.head_dim..b * width + (h + 1) * p.head_dim]);
                }
            }
        }
        sc.xq.quantize(&sc.emb, width);
        sc.key.resize(n * wide, 0.0);
        sc.value.resize(n * dim, 0.0);
        crate::quant::matmul_many(&mut [(&self.key, &mut sc.key[..]), (&self.value, &mut sc.value[..])], &sc.emb, &sc.xq);
        // per stream: how well the token's key fits the stream (normed both), through a signed square root
        sc.norm.resize(n * wide, 0.0);
        let mut gates = vec![0f32; n * k];
        let mut q = vec![0f32; dim];
        let mut kn = vec![0f32; dim];
        for b in 0..n {
            for s in 0..k {
                let at = (b * k + s) * dim;
                let w = s * dim..(s + 1) * dim;
                rms_norm_into(&mut kn, &sc.key[at..at + dim], &self.norm_key[w.clone()], eps);
                rms_norm_into(&mut q, &xhc[at..at + dim], &self.norm_query[w.clone()], eps);
                let v = dot_f32(&kn, &q) / (dim as f32).sqrt();
                let mag = v.abs().max(1e-6).sqrt();
                gates[b * k + s] = sigmoid(v.signum() * mag);
            }
        }
        // the gated value in every stream (kept in `emb`'s place as the convolution's input once normed)
        let mut gated = vec![0f32; n * wide];
        for b in 0..n {
            for s in 0..k {
                let at = (b * k + s) * dim;
                let gt = gates[b * k + s];
                for (o, &v) in gated[at..at + dim].iter_mut().zip(&sc.value[b * dim..(b + 1) * dim]) {
                    *o = v * gt;
                }
                rms_norm_into(&mut sc.norm[at..at + dim], &gated[at..at + dim], &self.norm_conv[s * dim..(s + 1) * dim], eps);
            }
        }
        // the causal convolution, taps `ngram` positions apart, over the history and the batch
        let dil = p.ngram;
        let at_time = |t: isize, c: usize, norm: &[f32]| -> f32 {
            if t >= 0 {
                norm[t as usize * wide + c]
            } else {
                let i = hist as isize + t; // history is oldest first
                if i >= 0 { conv_hist[i as usize * wide + c] } else { 0.0 }
            }
        };
        for b in 0..n {
            for c in 0..wide {
                let mut acc = 0f32;
                for tap in 0..p.kernel {
                    let back = ((p.kernel - 1 - tap) * dil) as isize;
                    acc += self.conv[c * p.kernel + tap] * at_time(b as isize - back, c, &sc.norm);
                }
                let conv = acc * sigmoid(acc);
                xhc[b * wide + c] += gated[b * wide + c] + conv;
            }
        }
        // the history moves on: the last `hist` positions of history + batch, and the last tokens
        let mut new_hist = vec![0f32; hist * wide];
        for i in 0..hist {
            let t = n as isize - hist as isize + i as isize;
            for c in 0..wide {
                new_hist[i * wide + c] = at_time(t, c, &sc.norm);
            }
        }
        conv_hist.copy_from_slice(&new_hist);
        let mut new_prev = vec![0f32; prev_n];
        for (i, v) in new_prev.iter_mut().enumerate() {
            // the token `prev_n - i` before the next one
            let back = prev_n - i;
            *v = if back <= n { tokens[n - back] as f32 + 1.0 } else { prev[i + n] };
        }
        prev.copy_from_slice(&new_prev);
    }
}

/// QSA's sizes (from the GGUF's attention.indexer.* keys).
#[derive(Debug, Clone, Copy)]
pub struct Qsa {
    pub heads: usize,
    pub head_dim: usize,
    /// tokens a query attends to at most (besides its unfinished block): top_k / kpool blocks
    pub top_k: usize,
    pub kpool: usize,
}

impl Qsa {
    pub fn from_gguf(g: &Gguf, arch: &str) -> Option<Qsa> {
        let u = |k: &str| g.get(&format!("{arch}.{k}")).and_then(Value::as_u64).map(|v| v as usize);
        let kpool = match g.get(&format!("{arch}.attention.compress_ratios")) {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).find(|&r| r > 0).map(|r| r as usize),
            _ => None,
        }?;
        // GHOST_INFER_QSA_TOPK: another budget (as llama.cpp's --override-kv <arch>.attention.indexer.top_k=int:N),
        // to check the sparse selection on short prompts
        let top_k = std::env::var("GHOST_INFER_QSA_TOPK").ok().and_then(|v| v.parse().ok()).or(u("attention.indexer.top_k"))?;
        let q = Qsa { heads: u("attention.indexer.head_count")?, head_dim: u("attention.indexer.key_length")?, top_k, kpool };
        (q.kpool > 1 && q.top_k % q.kpool == 0 && q.heads > 0 && q.head_dim > 0).then_some(q)
    }

    /// Blocks a query keeps at most.
    pub fn top_pools(&self) -> usize {
        self.top_k / self.kpool
    }
}

/// An attention layer's indexer: its own small query (heads x head_dim) and key (head_dim) from the block's input.
pub struct Indexer<'a> {
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

impl<'a> Indexer<'a> {
    pub fn load(g: &'a Gguf, l: usize, qsa: &Qsa, dim: usize) -> Result<Indexer<'a>, String> {
        let n = |s: &str| format!("blk.{l}.indexer.{s}.weight");
        let ix = Indexer { q: crate::model::matrix_of(g, &n("q_proj"))?, k: crate::model::matrix_of(g, &n("k_proj"))?, q_norm: crate::model::vector_of(g, &n("q_norm"))?, k_norm: crate::model::vector_of(g, &n("k_norm"))? };
        if ix.q.cols != dim || ix.q.rows != qsa.heads * qsa.head_dim || ix.k.cols != dim || ix.k.rows != qsa.head_dim || ix.q_norm.len() != qsa.head_dim || ix.k_norm.len() != qsa.head_dim {
            return Err(format!("layer {l}: indexer shapes do not match"));
        }
        Ok(ix)
    }
}

/// The positions a query at `p` attends to when it has more blocks than it keeps: the best `top_pools` blocks
/// (by sum over the heads of relu(q_h . k_block) / sqrt(head_dim)) and its unfinished block's tokens, in order.
/// None: every position up to p (dense).
pub fn qsa_select(qsa: &Qsa, q: &[f32], pooled: &[f32], p: usize) -> Option<Vec<u32>> {
    let (kp, hd) = (qsa.kpool, qsa.head_dim);
    let nv = (p + 1) / kp;
    // GHOST_INFER_QSA_DENSE=1: every position (only to compare)
    if nv <= qsa.top_pools() || std::env::var_os("GHOST_INFER_QSA_DENSE").is_some() {
        return None;
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scored: Vec<(f32, u32)> = (0..nv)
        .map(|b| {
            let k = &pooled[b * hd..(b + 1) * hd];
            let s: f32 = q.chunks_exact(hd).map(|qh| dot_f32(qh, k).max(0.0) * scale).sum();
            (s, b as u32)
        })
        .collect();
    let top = qsa.top_pools();
    scored.select_nth_unstable_by(top - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out: Vec<u32> = scored[..top].iter().flat_map(|&(_, b)| (0..kp as u32).map(move |i| b * kp as u32 + i)).collect();
    let tail = (p + 1) % kp;
    out.extend((p + 1 - tail..=p).map(|t| t as u32));
    out.sort_unstable();
    Some(out)
}
