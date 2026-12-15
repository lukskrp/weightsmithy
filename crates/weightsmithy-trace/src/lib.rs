//! Live tracing on a real transformer architecture (milestone: real-model candle hooks).
//!
//! A small decoder-only transformer in candle-core/candle-nn:
//! byte embedding -> N x (rmsnorm + masked MHA + residual + rmsnorm + MLP + residual)
//! -> final rmsnorm -> LM head. No RoPE yet (documented simplification;
//! content still differentiates traces, positions come later).
//!
//! Hooks record per-layer `resid_pre / attn_out / resid_mid / mlp_out / resid_post`
//! for every forward. Captures follow the LAT convention: last-token vector
//! of a layer's stream, contrasted across T+/T- prompt pairs and fed to
//! `weightsmithy_analyze::repe::extract_direction`.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{kv_cache::KvCache, ops, rotary_emb};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Config + deterministic init
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct TraceConfig {
    pub vocab: usize,
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub ff: usize,
    pub max_seq: usize,
    pub seed: u64,
    pub rope_theta: f64,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self { vocab: 256, dim: 16, heads: 4, layers: 2, ff: 32, max_seq: 64, seed: 0x5EED42, rope_theta: 10000.0 }
    }
}

/// splitmix64 — deterministic init without extra deps.
struct Rng(u64);

fn rand_mat(rng: &mut Rng, dev: &Device, rows: usize, cols: usize, scale: f32) -> Result<Tensor> {
    Ok(Tensor::from_vec(rng.fill(rows * cols, scale), (rows, cols), dev)?)
}

fn rand_vec(rng: &mut Rng, dev: &Device, n: usize, scale: f32) -> Result<Tensor> {
    Ok(Tensor::from_vec(rng.fill(n, scale), n, dev)?)
}

/// Temperature sampling over a logits row. temp <= 0 means greedy.
fn sample(logits: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    if temperature <= 0.0 {
        let mut best = 0;
        for (i, x) in logits.iter().enumerate() {
            if x > &logits[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut sum = 0.0f64;
    let mut probs = Vec::with_capacity(logits.len());
    for &l in logits {
        let p = (((l - max) / temperature) as f64).exp();
        probs.push(p);
        sum += p;
    }
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * sum;
    let mut acc = 0.0;
    for (i, p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i as u32;
        }
    }
    (logits.len() - 1) as u32
}
/// Standard RoPE tables, interleaved-pair convention (matches
/// `candle_nn::rotary_emb::rope_i`: pair (x[2i], x[2i+1]) rotates by
/// angle p * theta^(-2i/head_dim)).
/// Returns (cos, sin) each shaped (positions, head_dim/2).
pub fn rope_tables(max_seq: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; max_seq * half];
    let mut sin = vec![0.0f32; max_seq * half];
    for p in 0..max_seq {
        for i in 0..half {
            let freq = theta.powf(-((2 * i) as f64) / head_dim as f64);
            let a = (p as f64 * freq) as f32;
            cos[p * half + i] = a.cos();
            sin[p * half + i] = a.sin();
        }
    }
    (cos, sin)
}

/// Apply RoPE to (h, t, hd) q/k with (t, hd/2) tables via a batch dim.
/// Uses the interleaved (`rope_i`, Llama-style) convention matching `rope_tables`.
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let x4 = x.unsqueeze(0)?.contiguous()?;
    let y4 = rotary_emb::rope_i(&x4, cos, sin)?;
    Ok(y4.squeeze(0)?)
}
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn fill(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64; // [0,1)
                (u as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Model weights (plain tensors; matmuls inline so hooks see everything)
// ---------------------------------------------------------------------------

struct LayerWeights {
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    wu: Tensor,
    wd: Tensor,
    rms1: Tensor,
    rms2: Tensor,
}

pub struct TinyTransformer {
    cfg: TraceConfig,
    dev: Device,
    tok_emb: Tensor,
    layers: Vec<LayerWeights>,
    rms_f: Tensor,
    whead: Tensor,
}

impl TinyTransformer {
    pub fn new(cfg: TraceConfig) -> Result<Self> {
        anyhow::ensure!(cfg.dim % cfg.heads == 0, "dim must split across heads");
        let dev = Device::Cpu;
        let mut rng = Rng(cfg.seed);
        let tok_emb = rand_mat(&mut rng, &dev, cfg.vocab, cfg.dim, 0.08)?;
        let mut layers = Vec::new();
        for _ in 0..cfg.layers {
            layers.push(LayerWeights {
                wq: rand_mat(&mut rng, &dev, cfg.dim, cfg.dim, 0.08)?,
                wk: rand_mat(&mut rng, &dev, cfg.dim, cfg.dim, 0.08)?,
                wv: rand_mat(&mut rng, &dev, cfg.dim, cfg.dim, 0.08)?,
                wo: rand_mat(&mut rng, &dev, cfg.dim, cfg.dim, 0.08)?,
                wu: rand_mat(&mut rng, &dev, cfg.dim, cfg.ff, 0.08)?,
                wd: rand_mat(&mut rng, &dev, cfg.ff, cfg.dim, 0.08)?,
                rms1: rand_vec(&mut rng, &dev, cfg.dim, 0.02)?.affine(1.0, 1.0)?,
                rms2: rand_vec(&mut rng, &dev, cfg.dim, 0.02)?.affine(1.0, 1.0)?,
            });
        }
        let rms_f = rand_vec(&mut rng, &dev, cfg.dim, 0.02)?.affine(1.0, 1.0)?;
        let whead = rand_mat(&mut rng, &dev, cfg.dim, cfg.vocab, 0.05)?;
        Ok(Self { cfg, dev, tok_emb, layers, rms_f, whead })
    }

    pub fn config(&self) -> TraceConfig {
        self.cfg
    }

    /// Byte tokenizer: raw UTF-8 bytes, truncated to max_seq (min length 1).
    pub fn tokenize(&self, prompt: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = prompt.bytes().map(|b| b as u32).collect();
        ids.truncate(self.cfg.max_seq);
        if ids.is_empty() {
            ids.push(0);
        }
        ids
    }

    fn mask(&self, t: usize) -> Result<Tensor> {
        let mut m = vec![0.0f32; t * t];
        for i in 0..t {
            for j in (i + 1)..t {
                m[i * t + j] = -1e9;
            }
        }
        Tensor::from_vec(m, (t, t), &self.dev).map_err(anyhow::Error::from)
    }

    fn block(
        &self,
        lw: &LayerWeights,
        resid: &Tensor,
        mask: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        ablate: Option<&str>,
        rec: &mut LayerTrace,
    ) -> Result<Tensor> {
        let t = resid.dim(0)?;
        let h = self.cfg.heads;
        let hd = self.cfg.dim / h;
        rec.resid_pre = dump(resid)?;
        let n1 = ops::rms_norm(resid, &lw.rms1, 1e-5)?;
        let q = apply_rope(
            &n1.matmul(&lw.wq)?.reshape((t, h, hd))?.transpose(0, 1)?.contiguous()?,
            cos,
            sin,
        )?;
        let k = apply_rope(
            &n1.matmul(&lw.wk)?.reshape((t, h, hd))?.transpose(0, 1)?.contiguous()?,
            cos,
            sin,
        )?;
        let v = n1.matmul(&lw.wv)?.reshape((t, h, hd))?.transpose(0, 1)?.contiguous()?;
        let kt = k.transpose(1, 2)?.contiguous()?;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut scores = (q.matmul(&kt)?.affine(scale, 0.0)?.broadcast_add(mask))?;
        scores = ops::softmax_last_dim(&scores)?;
        let ctx = scores.matmul(&v)?.transpose(0, 1)?.reshape((t, self.cfg.dim))?;
        let mut attn_out = ctx.matmul(&lw.wo)?;
        if ablate == Some("attn") {
            attn_out = Tensor::zeros_like(&attn_out)?;
        }
        rec.attn_out = dump(&attn_out)?;
        let mid = (resid.broadcast_add(&attn_out))?;
        rec.resid_mid = dump(&mid)?;
        let n2 = ops::rms_norm(&mid, &lw.rms2, 1e-5)?;
        let mut mlp_out = ops::silu(&n2.matmul(&lw.wu)?)?.matmul(&lw.wd)?;
        if ablate == Some("mlp") {
            mlp_out = Tensor::zeros_like(&mlp_out)?;
        }
        rec.mlp_out = dump(&mlp_out)?;
        let post = mid.broadcast_add(&mlp_out)?;
        rec.resid_post = dump(&post)?;
        Ok(post)
    }

    /// Full forward with hooks. `ablate` optionally zeroes one node
    /// ("attn" or "mlp") in `ablate_layer` — the activation-patching primitive.
    pub fn forward(&self, prompt: &str, ablate_layer: Option<usize>, ablate: Option<&str>) -> Result<FullTrace> {
        let ids = self.tokenize(prompt);
        let t = ids.len();
        let idt = Tensor::from_vec(ids, t, &self.dev)?;
        let mut resid = self.tok_emb.index_select(&idt, 0)?.to_dtype(DType::F32)?;
        let mask = self.mask(t)?;
        let hd = self.cfg.dim / self.cfg.heads;
        let (cos_all, sin_all) = rope_tables(t.max(1), hd, self.cfg.rope_theta);
        let cos = Tensor::from_vec(cos_all, (t.max(1), hd / 2), &self.dev)?;
        let sin = Tensor::from_vec(sin_all, (t.max(1), hd / 2), &self.dev)?;
        let mut layers_out = Vec::new();
        for (i, lw) in self.layers.iter().enumerate() {
            let mut rec = LayerTrace::default();
            let abl = if ablate_layer == Some(i) { ablate } else { None };
            resid = self.block(lw, &resid, &mask, &cos, &sin, abl, &mut rec)?;
            layers_out.push(rec);
        }
        let normed = ops::rms_norm(&resid, &self.rms_f, 1e-5)?;
        let logits = normed.matmul(&self.whead)?;
        let logits_dump = dump(&logits)?;
        Ok(FullTrace { prompt: prompt.to_string(), layers: layers_out, logits: logits_dump })
    }

    /// Single-token step with KV-cache (no mask needed: causal by construction).
    /// Returns the logits row for this position plus this step's hook records.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        x_tok: &Tensor,
        cos_row: &Tensor,
        sin_row: &Tensor,
        caches: &mut [KvCache],
        ablate_layer: Option<usize>,
        ablate: Option<&str>,
    ) -> Result<(Vec<f32>, Vec<LayerTrace>)> {
        let h = self.cfg.heads;
        let hd = self.cfg.dim / h;
        let mut resid = x_tok.clone();
        let mut recs = Vec::new();
        for (i, lw) in self.layers.iter().enumerate() {
            let mut rec = LayerTrace::default();
            rec.resid_pre = dump(&resid)?;
            let n1 = ops::rms_norm(&resid, &lw.rms1, 1e-5)?;
            let q = apply_rope(
                &n1.matmul(&lw.wq)?.reshape((1, h, hd))?.transpose(0, 1)?.contiguous()?,
                cos_row,
                sin_row,
            )?;
            let k = apply_rope(
                &n1.matmul(&lw.wk)?.reshape((1, h, hd))?.transpose(0, 1)?.contiguous()?,
                cos_row,
                sin_row,
            )?;
            let v = n1.matmul(&lw.wv)?.reshape((1, h, hd))?.transpose(0, 1)?.contiguous()?;
            let (k_all, v_all) = caches[i].append(&k, &v)?;
            let scale = 1.0 / (hd as f64).sqrt();
            let scores = q.matmul(&k_all.transpose(1, 2)?)?.affine(scale, 0.0)?;
            let probs = ops::softmax_last_dim(&scores)?;
            let ctx = probs.matmul(&v_all)?.transpose(0, 1)?.reshape((1, self.cfg.dim))?;
            let mut attn_out = ctx.matmul(&lw.wo)?;
            let abl = if ablate_layer == Some(i) { ablate } else { None };
            if abl == Some("attn") {
                attn_out = Tensor::zeros_like(&attn_out)?;
            }
            rec.attn_out = dump(&attn_out)?;
            let mid = resid.broadcast_add(&attn_out)?;
            rec.resid_mid = dump(&mid)?;
            let n2 = ops::rms_norm(&mid, &lw.rms2, 1e-5)?;
            let mut mlp_out = ops::silu(&n2.matmul(&lw.wu)?)?.matmul(&lw.wd)?;
            if abl == Some("mlp") {
                mlp_out = Tensor::zeros_like(&mlp_out)?;
            }
            rec.mlp_out = dump(&mlp_out)?;
            resid = mid.broadcast_add(&mlp_out)?;
            rec.resid_post = dump(&resid)?;
            recs.push(rec);
        }
        let logits = ops::rms_norm(&resid, &self.rms_f, 1e-5)?.matmul(&self.whead)?;
        let row = logits.flatten_all()?.to_vec1::<f32>()?;
        Ok((row, recs))
    }

    /// Autoregressive generation: prefill the prompt through the cache,
    /// then sample step by step. Returns tokens (prompt + generated).
    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        seed: u64,
        eos: Option<u32>,
    ) -> Result<GenOutput> {
        let mut ids = self.tokenize(prompt);
        let hd = self.cfg.dim / self.cfg.heads;
        let (cos_all, sin_all) = rope_tables(self.cfg.max_seq, hd, self.cfg.rope_theta);
        let cos_t = Tensor::from_vec(cos_all, (self.cfg.max_seq, hd / 2), &self.dev)?;
        let sin_t = Tensor::from_vec(sin_all, (self.cfg.max_seq, hd / 2), &self.dev)?;
        let mut caches: Vec<KvCache> =
            (0..self.cfg.layers).map(|_| KvCache::new(1, self.cfg.max_seq)).collect();
        // Prefill through the cache (same code path as decoding).
        let mut last: Vec<f32> = vec![0.0; self.cfg.vocab];
        for pos in 0..ids.len() {
            let idt = Tensor::from_vec(vec![ids[pos]], 1, &self.dev)?;
            let x = self.tok_emb.index_select(&idt, 0)?.to_dtype(DType::F32)?;
            let (row, _) = self.step(
                &x,
                &cos_t.narrow(0, pos, 1)?,
                &sin_t.narrow(0, pos, 1)?,
                &mut caches,
                None,
                None,
            )?;
            last = row;
        }
        let mut rng = Rng(seed);
        let mut gen = 0usize;
        for _ in 0..max_tokens {
            if ids.len() >= self.cfg.max_seq {
                break;
            }
            let tok = sample(&last, temperature, &mut rng);
            ids.push(tok);
            gen += 1;
            if eos == Some(tok) {
                break;
            }
            let pos = ids.len() - 1;
            let idt = Tensor::from_vec(vec![tok], 1, &self.dev)?;
            let x = self.tok_emb.index_select(&idt, 0)?.to_dtype(DType::F32)?;
            let (row, _) = self.step(
                &x,
                &cos_t.narrow(0, pos, 1)?,
                &sin_t.narrow(0, pos, 1)?,
                &mut caches,
                None,
                None,
            )?;
            last = row;
        }
        let bytes: Vec<u8> = ids.iter().map(|&b| b as u8).collect();
        Ok(GenOutput {
            text: String::from_utf8_lossy(&bytes).into_owned(),
            tokens: ids,
            steps: gen,
        })
    }

    /// Last-token residual stream of one layer — the LAT readout.
    pub fn last_token(&self, prompt: &str, layer: usize, key: &str) -> Result<Vec<f32>> {
        let tr = self.forward(prompt, None, None)?;
        let rec = tr.layers.get(layer).with_context(|| format!("no layer {layer}"))?;
        let seq = match key {
            "resid_pre" => &rec.resid_pre,
            "attn_out" => &rec.attn_out,
            "resid_mid" => &rec.resid_mid,
            "mlp_out" => &rec.mlp_out,
            "resid_post" => &rec.resid_post,
            _ => anyhow::bail!("unknown stream key '{key}'"),
        };
        let t = seq.shape[0];
        Ok(seq.data[(t - 1) * self.cfg.dim..].to_vec())
    }

    /// Top predicted byte at the last position (for CLI display).
    pub fn top_byte(&self, prompt: &str) -> Result<u32> {
        let tr = self.forward(prompt, None, None)?;
        let t = tr.logits.shape[0];
        let v = self.cfg.vocab;
        let row = &tr.logits.data[(t - 1) * v..];
        let mut best = 0;
        for (i, x) in row.iter().enumerate() {
            if x > &row[best] {
                best = i;
            }
        }
        Ok(best as u32)
    }
}

fn dump(t: &Tensor) -> Result<Mat> {
    let shape = t.dims().to_vec();
    let flat = t.flatten_all()?.to_vec1::<f32>()?;
    Ok(Mat { shape, data: flat })
}

// ---------------------------------------------------------------------------
// Trace types (serializable) + captures bridge
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Mat {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LayerTrace {
    pub resid_pre: Mat,
    pub attn_out: Mat,
    pub resid_mid: Mat,
    pub mlp_out: Mat,
    pub resid_post: Mat,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FullTrace {
    pub prompt: String,
    pub layers: Vec<LayerTrace>,
    pub logits: Mat,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GenOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub steps: usize,
}

/// Build one `ContrastCapture` for a single layer stream from live traces.
pub fn build_capture(
    concept: &str,
    layer: usize,
    stream: &str,
    seed: u64,
    model: &TinyTransformer,
    pairs: &[(String, String)],
) -> Result<weightsmithy_analyze::repe::ContrastCapture> {
    use weightsmithy_analyze::repe::{ContrastCapture, ContrastPair};
    let dim = model.config().dim;
    let mut out = Vec::new();
    for (i, (plus, minus)) in pairs.iter().enumerate() {
        out.push(ContrastPair {
            id: format!("pair{i}"),
            plus: model.last_token(plus, layer, stream)?,
            minus: model.last_token(minus, layer, stream)?,
        });
    }
    let cap = ContrastCapture {
        concept: concept.to_string(),
        activation_key: format!("blocks.{layer}.{stream}"),
        dim,
        seed,
        pairs: out,
    };
    cap.validate()?;
    Ok(cap)
}

/// Sweep helper: one capture per layer (LayerNavigator-style triage input).
pub fn build_all_layers(
    concept: &str,
    stream: &str,
    seed: u64,
    model: &TinyTransformer,
    pairs: &[(String, String)],
) -> Result<HashMap<usize, weightsmithy_analyze::repe::ContrastCapture>> {
    let mut map = HashMap::new();
    for l in 0..model.config().layers {
        map.insert(l, build_capture(concept, l, stream, seed, model, pairs)?);
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> TinyTransformer {
        TinyTransformer::new(TraceConfig { dim: 16, heads: 4, layers: 2, ff: 32, ..Default::default() }).unwrap()
    }

    #[test]
    fn forward_is_deterministic_and_sized() {
        let m = tiny();
        let a = m.forward("hello leaves", None, None).unwrap();
        let b = m.forward("hello leaves", None, None).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.layers.len(), 2);
        assert_eq!(a.layers[0].resid_post.shape, vec![12, 16]);
        assert_eq!(a.logits.shape, vec![12, 256]);
    }

    #[test]
    fn traces_differ_by_content() {
        let m = tiny();
        let a = m.last_token("leaves", 1, "resid_post").unwrap();
        let b = m.last_token("quantum zebra", 1, "resid_post").unwrap();
        assert_ne!(a, b);
        assert_eq!(a.len(), 16);
    }

    #[test]
    fn ablation_is_causal() {
        // Zeroing a node's output must move the logits: hooks capture causal nodes.
        let m = tiny();
        let base = m.forward("hello leaves", None, None).unwrap();
        let cut = m.forward("hello leaves", Some(1), Some("mlp")).unwrap();
        assert_ne!(base.logits.data, cut.logits.data);
        // ...but untouched layers must match exactly.
        assert_eq!(base.layers[0].resid_post, cut.layers[0].resid_post);
        assert_ne!(base.layers[1].resid_post, cut.layers[1].resid_post);
    }

    #[test]
    fn captures_feed_direction_pipeline() {
        use weightsmithy_analyze::repe::extract_direction;
        let m = tiny();
        let pairs = vec![
            ("terse leaves".to_string(), "verbose leaves".to_string()),
            ("terse rivers".to_string(), "verbose rivers".to_string()),
            ("terse ocean".to_string(), "verbose ocean".to_string()),
            ("terse desert".to_string(), "verbose desert".to_string()),
        ];
        let cap = build_capture("terse", 1, "resid_post", 42, &m, &pairs).unwrap();
        assert_eq!(cap.dim, 16);
        let d = extract_direction(&cap, "top-pc").unwrap();
        assert_eq!(d.dim, 16);
        assert!(d.mean_cosine.is_finite());
    }

    #[test]
    fn rope_matches_hand_rotation() {
        use candle_core::{DType, Device, Tensor};
        // head_dim 4 -> pairs (0,1) angle p*1.0, (2,3) angle p*0.01.
        let (cos_all, sin_all) = rope_tables(4, 4, 10000.0);
        let dev = Device::Cpu;
        let cos = Tensor::from_vec(cos_all, (4, 2), &dev).unwrap();
        let sin = Tensor::from_vec(sin_all, (4, 2), &dev).unwrap();
        // Position 1, x = [1,0, 1,0] -> [cos1, sin1, cos0.01, sin0.01].
        // (Interleaved `rope_i` convention: each adjacent pair rotates together.)
        let x = Tensor::from_vec(vec![1.0f32, 0.0, 1.0, 0.0], (1, 1, 1, 4), &dev).unwrap();
        let y = rotary_emb::rope_i(
            &x,
            &cos.narrow(0, 1, 1).unwrap(),
            &sin.narrow(0, 1, 1).unwrap(),
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        assert!((y[0] - 1.0f32.cos()).abs() < 1e-5, "got {y:?}");
        assert!((y[1] - 1.0f32.sin()).abs() < 1e-5, "got {y:?}");
        assert!((y[2] - 0.01f32.cos()).abs() < 1e-5, "got {y:?}");
        assert!((y[3] - 0.01f32.sin()).abs() < 1e-5, "got {y:?}");
        let _ = DType::F32;
    }

    #[test]
    fn kv_cache_matches_full_forward() {
        // Stepwise prefill through the cache must equal the masked full forward.
        let m = tiny();
        let full = m.forward("hello leaves", None, None).unwrap();
        let t = 12; // len("hello leaves")
        let v = 256;
        let full_last = &full.logits.data[(t - 1) * v..];
        // Reproduce prefill stepwise via generate with max_tokens 0.
        let gen = m.generate("hello leaves", 0, 0.0, 7, None).unwrap();
        assert_eq!(gen.steps, 0);
        assert_eq!(gen.tokens.len(), t);
        // Now one greedy step from each path must agree: compare generate's
        // first token against a manual argmax of the full-forward last row.
        let mut best = 0;
        for (i, x) in full_last.iter().enumerate() {
            if x > &full_last[best] {
                best = i;
            }
        }
        let gen1 = m.generate("hello leaves", 1, 0.0, 7, None).unwrap();
        assert_eq!(gen1.tokens[t], best as u32);
    }

    #[test]
    fn generate_is_deterministic_and_stops() {
        let m = tiny();
        let a = m.generate("abc", 8, 0.0, 99, None).unwrap();
        let b = m.generate("abc", 8, 0.0, 99, None).unwrap();
        assert_eq!(a, b);
        assert!(a.steps <= 8);
        // EOS stop: feed a byte we force as EOS after 1 step is enough to check plumbing.
        let eos_tok = a.tokens[3];
        let c = m.generate("abc", 8, 0.0, 99, Some(eos_tok)).unwrap();
        assert!(c.steps <= a.steps);
    }
}
