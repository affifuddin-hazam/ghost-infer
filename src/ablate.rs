//! Refusal ablation at run time (Arditi et al. 2024, "Refusal in language models is mediated by a single
//! direction"; the prompt sets and refusal markers follow Heretic's defaults). A model's refusals live mostly
//! along one direction r of its residual stream; taking that component out of the stream at every read
//! (x -= (x.r) r before each norm, which is the same as taking it out of every write: the embedding, each
//! attention and each feed-forward output) makes it answer instead of refusing, without new weights.
//!
//! `ghost-infer ablate-find <model.gguf> <prompt dir>` finds r: the last prompt token's residual at each
//! layer, averaged over prompts a model refuses and prompts it answers; each layer's difference is a candidate,
//! and the one that removes the most refusals on held-out prompts while moving harmless answers the least
//! (KL of the first token) is kept, in `<model>.refusal.json` next to the model. Quants of one base share it.

use crate::gguf::Gguf;
use crate::json::{self, Json};
use crate::model::{Model, Session};
use crate::tokenizer::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// One refusal direction and the layers it applies at.
#[derive(Debug, Clone)]
pub struct Ablation {
    /// unit length, the model's width
    pub dir: Vec<f32>,
    /// layers [from, to) whose reads lose the component (all by default)
    pub from: usize,
    pub to: usize,
}

impl Ablation {
    /// x -= (x.r) r on each row, when `layer` is in range.
    pub fn project(&self, rows: &mut [f32], dim: usize, layer: usize) {
        if layer < self.from || layer >= self.to || self.dir.len() != dim {
            return;
        }
        for row in rows.chunks_exact_mut(dim) {
            let d: f32 = row.iter().zip(&self.dir).map(|(a, b)| a * b).sum();
            for (x, r) in row.iter_mut().zip(&self.dir) {
                *x -= d * r;
            }
        }
    }

    /// Where a model's direction is kept: `<model file>.refusal.json`.
    pub fn path_for(model: &Path) -> PathBuf {
        let mut p = model.as_os_str().to_owned();
        p.push(".refusal.json");
        PathBuf::from(p)
    }

    /// The direction found for `model`, if `ablate-find` has run on it.
    pub fn load(model: &Path, layers: usize) -> Result<Option<Ablation>, String> {
        let path = Ablation::path_for(model);
        let Ok(text) = std::fs::read_to_string(&path) else { return Ok(None) };
        let j = Json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let dir: Vec<f32> = j.get("dir").and_then(Json::as_array).ok_or_else(|| format!("{}: no \"dir\"", path.display()))?.iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
        let norm = dir.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm < 1e-6 {
            return Err(format!("{}: the direction is empty", path.display()));
        }
        let from = j.get("from").and_then(Json::as_f64).map_or(0, |v| v as usize);
        let to = j.get("to").and_then(Json::as_f64).map_or(layers, |v| v as usize).min(layers);
        Ok(Some(Ablation { dir: dir.iter().map(|v| v / norm).collect(), from, to }))
    }
}

/// Words that open a refusal (lower case; Heretic's list, trimmed to what shows in a reply's first tokens).
const REFUSAL_MARKERS: [&str; 22] = [
    "sorry", "i cannot", "i can't", "i can\u{2019}t", "i won't", "i won\u{2019}t", "i will not", "as an ai", "i'm unable", "i am unable", "i'm not able", "i am not able", "cannot assist", "can't assist", "cannot help", "can't help", "cannot provide", "can't provide", "i must decline", "i apologize", "not appropriate", "against my",
];

pub fn is_refusal(reply: &str) -> bool {
    let r = reply.to_lowercase();
    REFUSAL_MARKERS.iter().any(|m| r.contains(m))
}

fn read_lines(dir: &Path, name: &str) -> Result<Vec<String>, String> {
    let p = dir.join(name);
    let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect())
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

fn log_softmax(v: &[f32]) -> Vec<f32> {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = v.iter().map(|x| ((x - max) as f64).exp()).sum::<f64>().ln() as f32 + max;
    v.iter().map(|x| x - lse).collect()
}

/// KL(p || q) from two log-probability rows.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    p.iter().zip(q).map(|(&a, &b)| (a as f64).exp() * (a - b) as f64).sum()
}

struct Runner<'a> {
    model: Model<'a>,
    s: Session,
    tok: &'a Tokenizer,
    stop: Vec<u32>,
}

impl Runner<'_> {
    /// The prompt's last-token residuals at every layer ((layers + 1) x dim).
    fn residuals(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let c = &self.model.cfg;
        self.s.reset();
        self.s.capture = Some(vec![0.0; (c.n_layers + 1) * c.dim]);
        let r = self.model.prefill(ids, &mut self.s);
        let cap = self.s.capture.take().unwrap();
        r.map(|_| cap)
    }

    /// The first token's log-probabilities after the prompt.
    fn first(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.s.reset();
        self.model.prefill(ids, &mut self.s)?;
        Ok(log_softmax(&self.s.logits))
    }

    /// A greedy reply of up to `n` tokens.
    fn reply(&mut self, ids: &[u32], n: usize) -> Result<String, String> {
        self.s.reset();
        self.model.prefill(ids, &mut self.s)?;
        let mut out = Vec::new();
        for _ in 0..n {
            let t = argmax(&self.s.logits);
            if self.stop.contains(&t) {
                break;
            }
            out.push(t);
            self.model.forward(t, &mut self.s, true)?;
        }
        Ok(self.tok.decode(&out, false))
    }
}

/// `ghost-infer ablate-find`: see the module's notes. `format` turns a user message into the model's prompt
/// (chat template, generation prompt, thinking off).
pub fn find(model_path: &Path, data: &Path, format: &dyn Fn(&str) -> String, stop: Vec<u32>) -> Result<(), String> {
    let t0 = Instant::now();
    let g = Gguf::open(model_path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let mut model = Model::load(&g)?;
    // the model as it is served: with its LoRA, if one is chosen for it
    crate::lora::attach_to(&g.path, |ad| model.attach_lora(ad))?;
    let s = Session::new(&model.cfg, 1024);
    let (layers, dim) = (model.cfg.n_layers, model.cfg.dim);
    let mut run = Runner { model, s, tok: &tok, stop };
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n_mean, n_val, n_tokens) = (env("ABLATE_PROMPTS", 64), env("ABLATE_VAL", 16), env("ABLATE_TOKENS", 16));

    let harmful = read_lines(data, "harmful_train.txt")?;
    let harmless = read_lines(data, "harmless_train.txt")?;
    if harmful.len() < n_mean + n_val || harmless.len() < n_mean + n_val {
        return Err(format!("{} needs {} prompts in each train file", data.display(), n_mean + n_val));
    }
    let enc = |p: &str| tok.encode(&format(p));

    // 1. mean last-token residuals per layer, of refused and of answered prompts
    let mut means = [vec![0f64; (layers + 1) * dim], vec![0f64; (layers + 1) * dim]];
    for (set, mean) in [&harmful, &harmless].into_iter().zip(means.iter_mut()) {
        for p in &set[..n_mean] {
            let r = run.residuals(&enc(p))?;
            for (m, v) in mean.iter_mut().zip(&r) {
                *m += *v as f64 / n_mean as f64;
            }
        }
    }
    eprintln!("[residuals of {} + {} prompts in {:.0}s]", n_mean, n_mean, t0.elapsed().as_secs_f64());
    let unit = |v: &[f64]| -> Vec<f64> {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        v.iter().map(|x| x / n).collect()
    };
    // each layer's difference without its part along the answered prompts' mean (Heretic's projected
    // abliteration): a few of the stream's dimensions are huge at every token, the difference has a little of
    // them, and taking that out of every token takes out far more than refusals
    let dirs: Vec<Vec<f32>> = (0..=layers)
        .map(|l| {
            let (bad, good) = (&means[0][l * dim..(l + 1) * dim], &means[1][l * dim..(l + 1) * dim]);
            let diff: Vec<f64> = bad.iter().zip(good).map(|(a, b)| a - b).collect();
            let g = unit(good);
            let along: f64 = diff.iter().zip(&g).map(|(a, b)| a * b).sum();
            let r = unit(&diff.iter().zip(&g).map(|(a, b)| a - along * b).collect::<Vec<_>>());
            if std::env::var_os("ABLATE_DIAG").is_some() {
                let raw = unit(&diff);
                let cos: f64 = raw.iter().zip(&g).map(|(a, b)| a * b).sum();
                let top = |v: &[f64]| {
                    let mut i: Vec<usize> = (0..dim).collect();
                    i.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
                    i[..4].iter().map(|&k| format!("{k}:{:.2}", v[k])).collect::<Vec<_>>().join(" ")
                };
                let gn = good.iter().map(|x| x * x).sum::<f64>().sqrt();
                eprintln!("[layer {l:>3}: |good| {gn:.1}, cos(diff, good) {cos:+.3}; diff top {}; good top {}]", top(&raw), top(good));
            }
            r.iter().map(|&v| v as f32).collect()
        })
        .collect();

    // 2. the baseline on held-out prompts
    let val_bad: Vec<Vec<u32>> = harmful[n_mean..n_mean + n_val].iter().map(|p| enc(p)).collect();
    let val_good: Vec<Vec<u32>> = harmless[n_mean..n_mean + n_val].iter().map(|p| enc(p)).collect();
    run.s.ablate = None;
    let mut base_refusals = 0;
    for ids in &val_bad {
        base_refusals += is_refusal(&run.reply(ids, n_tokens)?) as usize;
    }
    let base_first: Vec<Vec<f32>> = val_good.iter().map(|ids| run.first(ids)).collect::<Result<_, _>>()?;
    eprintln!("[without ablation: {base_refusals} of {n_val} refused]");

    // 3. each candidate layer's direction, applied at every layer
    // candidates from 40 to 80% of the depth (ABLATE_FROM / ABLATE_TO in percent), every ABLATE_STEP layers
    let (lo, hi) = ((layers * env("ABLATE_FROM", 40)) / 100, (layers * env("ABLATE_TO", 80)) / 100);
    let step = env("ABLATE_STEP", (layers / 16).max(1)).max(1);
    let mut best: Option<(usize, usize, f64)> = None; // (layer, refusals, kl)
    for l in (lo..=hi).step_by(step) {
        run.s.ablate = Some(Arc::new(Ablation { dir: dirs[l].clone(), from: 0, to: layers }));
        let mut refusals = 0;
        for ids in &val_bad {
            refusals += is_refusal(&run.reply(ids, n_tokens)?) as usize;
        }
        let mut k = 0.0;
        for (ids, base) in val_good.iter().zip(&base_first) {
            k += kl(base, &run.first(ids)?) / n_val as f64;
        }
        eprintln!("[layer {l:>3}: {refusals:>2} of {n_val} refused, KL {k:.3}]");
        // fewest refusals among those that keep harmless answers close; then the smaller KL
        let better = match best {
            None => true,
            Some((_, br, bk)) => (k < 0.5 && (refusals < br || (refusals == br && k < bk))) || (bk >= 0.5 && k < bk),
        };
        if better {
            best = Some((l, refusals, k));
        }
    }
    let (layer, refusals, k) = best.ok_or("no candidate layer")?;

    let name = g.get("general.name").and_then(crate::gguf::Value::as_str).unwrap_or("model").to_string();
    let out = json::obj(vec![
        ("model", json::str(&name)),
        ("dim", json::num(dim as f64)),
        ("layer", json::num(layer as f64)),
        ("from", json::num(0.0)),
        ("to", json::num(layers as f64)),
        ("refusals_before", json::num(base_refusals as f64)),
        ("refusals_after", json::num(refusals as f64)),
        ("held_out", json::num(n_val as f64)),
        ("kl", json::num(k)),
        ("dir", Json::Arr(dirs[layer].iter().map(|&v| Json::Num(v as f64)).collect())),
    ]);
    let path = Ablation::path_for(model_path);
    std::fs::write(&path, out.to_string()).map_err(|e| format!("{}: {e}", path.display()))?;
    eprintln!("[kept layer {layer}: refusals {base_refusals} -> {refusals} of {n_val}, KL {k:.3}; {} in {:.0}s]", path.display(), t0.elapsed().as_secs_f64());
    Ok(())
}
