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
use candle_nn::ops;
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
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self { vocab: 256, dim: 16, heads: 4, layers: 2, ff: 32, max_seq: 64, seed: 0x5EED42 }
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
        ablate: Option<&str>,
        rec: &mut LayerTrace,
    ) -> Result<Tensor> {
        let t = resid.dim(0)?;
        let h = self.cfg.heads;
        let hd = self.cfg.dim / h;
        rec.resid_pre = dump(resid)?;
        let n1 = ops::rms_norm(resid, &lw.rms1, 1e-5)?;
        let q = n1.matmul(&lw.wq)?.reshape((t, h, hd))?.transpose(0, 1)?.contiguous()?;
        let k = n1.matmul(&lw.wk)?.reshape((t, h, hd))?.transpose(0, 1)?.contiguous()?;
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
        let mut layers_out = Vec::new();
        for (i, lw) in self.layers.iter().enumerate() {
            let mut rec = LayerTrace::default();
            let abl = if ablate_layer == Some(i) { ablate } else { None };
            resid = self.block(lw, &resid, &mask, abl, &mut rec)?;
            layers_out.push(rec);
        }
        let normed = ops::rms_norm(&resid, &self.rms_f, 1e-5)?;
        let logits = normed.matmul(&self.whead)?;
        let logits_dump = dump(&logits)?;
        Ok(FullTrace { prompt: prompt.to_string(), layers: layers_out, logits: logits_dump })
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
}
