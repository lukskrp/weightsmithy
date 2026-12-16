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
use weightsmithy_core::{Steering, Stream as ResidualStream};

// ---------------------------------------------------------------------------
// Config + deterministic init
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct TraceConfig {
    pub vocab: usize,
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub layers: usize,
    pub ff: usize,
    pub max_seq: usize,
    pub seed: u64,
    pub rope_theta: f64,
    /// true = adjacent-pair (`rope_i`, Llama-interleaved); false = halves (`rope`, NeoX).
    /// SmolLM2 sets `rope_interleaved: false`.
    pub rope_interleaved: bool,
    /// If true, lm_head shares the token embedding (no separate head matrix).
    pub tie_embeddings: bool,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self { vocab: 256, dim: 16, heads: 4, kv_heads: 4, layers: 2, ff: 32, max_seq: 64, seed: 0x5EED42, rope_theta: 10000.0, rope_interleaved: true, tie_embeddings: false }
    }
}

impl TraceConfig {
    fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.dim % self.heads == 0, "dim must split across heads");
        anyhow::ensure!(
            self.heads % self.kv_heads == 0,
            "heads ({}) must be a multiple of kv_heads ({})",
            self.heads,
            self.kv_heads
        );
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }
}

fn default_true() -> bool {
    true
}

/// Subset of HF Llama `config.json` needed to build a `TraceConfig`
/// and verify weight shapes on load.
#[derive(Debug, Clone, Deserialize)]
pub struct LlamaHfConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub vocab_size: usize,
    #[serde(default = "default_true")]
    pub rope_interleaved: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl LlamaHfConfig {
    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(anyhow::Error::from)
    }

    pub fn to_trace_config(&self, max_seq: usize) -> TraceConfig {
        TraceConfig {
            vocab: self.vocab_size,
            dim: self.hidden_size,
            heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            layers: self.num_hidden_layers,
            ff: self.intermediate_size,
            max_seq,
            seed: 0,
            rope_theta: self.rope_theta,
            rope_interleaved: self.rope_interleaved,
            tie_embeddings: self.tie_word_embeddings,
        }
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
/// top_k > 0 keeps only the k highest-logit tokens before tempering.
fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> u32 {
    if temperature <= 0.0 {
        return argmax(logits);
    }
    // Restrict to top-k (by logit), preserving original indices.
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let k = top_k.min(logits.len()).max(1);
    order.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let kept = &order[..k];
    let max = kept.iter().fold(f32::NEG_INFINITY, |a, &i| a.max(logits[i]));
    let mut sum = 0.0f64;
    let mut probs = Vec::with_capacity(k);
    for &i in kept {
        let p = (((logits[i] - max) / temperature) as f64).exp();
        probs.push((i, p));
        sum += p;
    }
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * sum;
    let mut acc = 0.0;
    for (i, p) in probs {
        acc += p;
        if u < acc {
            return i as u32;
        }
    }
    kept[k - 1] as u32
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in logits.iter().enumerate() {
        if x > &logits[best] {
            best = i;
        }
    }
    best as u32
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
/// `interleaved` selects the pair convention (see `TraceConfig::rope_interleaved`).
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor, interleaved: bool) -> Result<Tensor> {
    let x4 = x.unsqueeze(0)?.contiguous()?;
    let y4 = if interleaved {
        rotary_emb::rope_i(&x4, cos, sin)?
    } else {
        rotary_emb::rope(&x4, cos, sin)?
    };
    Ok(y4.squeeze(0)?)
}

/// Repeat each kv head `n_rep` times for grouped-query attention.
/// (h_kv, t, hd) -> (h_kv * n_rep, t, hd), heads interleaved in order.
fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (hk, t, hd) = x.dims3()?;
    let y = x.unsqueeze(1)?.broadcast_as((hk, n_rep, t, hd))?.reshape((hk * n_rep, t, hd))?;
    Ok(y.contiguous()?)
}

/// Row-major transpose of a flat (rows, cols) matrix.
fn transpose_flat(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = w[r * cols + c];
        }
    }
    out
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
    wg: Tensor,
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
        cfg.validate()?;
        let dev = Device::Cpu;
        let mut rng = Rng(cfg.seed);
        let hd = cfg.dim / cfg.heads;
        let tok_emb = rand_mat(&mut rng, &dev, cfg.vocab, cfg.dim, 0.08)?;
        let mut layers = Vec::new();
        for _ in 0..cfg.layers {
            layers.push(LayerWeights {
                wq: rand_mat(&mut rng, &dev, cfg.dim, cfg.heads * hd, 0.08)?,
                wk: rand_mat(&mut rng, &dev, cfg.dim, cfg.kv_heads * hd, 0.08)?,
                wv: rand_mat(&mut rng, &dev, cfg.dim, cfg.kv_heads * hd, 0.08)?,
                wo: rand_mat(&mut rng, &dev, cfg.heads * hd, cfg.dim, 0.08)?,
                wg: rand_mat(&mut rng, &dev, cfg.dim, cfg.ff, 0.08)?,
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
        layer: usize,
        resid: &Tensor,
        mask: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        ablate: Option<&str>,
        steering: &[weightsmithy_core::Steering],
        rec: &mut LayerTrace,
    ) -> Result<Tensor> {
        let t = resid.dim(0)?;
        let h = self.cfg.heads;
        let hkv = self.cfg.kv_heads;
        let rep = h / hkv.max(1);
        let hd = self.cfg.dim / h;
        let resid = apply_steer(resid, &self.dev, layer, ResidualStream::ResidPre, steering)?;
        rec.resid_pre = dump(&resid)?;
        let n1 = ops::rms_norm(&resid, &lw.rms1, 1e-5)?;
        let q = apply_rope(
            &n1.matmul(&lw.wq)?.reshape((t, h, hd))?.transpose(0, 1)?.contiguous()?,
            cos,
            sin,
            self.cfg.rope_interleaved,
        )?;
        let k = repeat_kv(
            &apply_rope(
                &n1.matmul(&lw.wk)?.reshape((t, hkv, hd))?.transpose(0, 1)?.contiguous()?,
                cos,
                sin,
                self.cfg.rope_interleaved,
            )?,
            rep,
        )?;
        let v = repeat_kv(
            &n1.matmul(&lw.wv)?.reshape((t, hkv, hd))?.transpose(0, 1)?.contiguous()?,
            rep,
        )?;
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
        let mid = apply_steer(&resid.broadcast_add(&attn_out)?, &self.dev, layer, ResidualStream::ResidMid, steering)?;
        rec.resid_mid = dump(&mid)?;
        let n2 = ops::rms_norm(&mid, &lw.rms2, 1e-5)?;
        // SwiGLU: (silu(x @ Wg) * (x @ Wu)) @ Wd.
        let gate = ops::silu(&n2.matmul(&lw.wg)?)?;
        let up = n2.matmul(&lw.wu)?;
        let mut mlp_out = gate.broadcast_mul(&up)?.matmul(&lw.wd)?;
        if ablate == Some("mlp") {
            mlp_out = Tensor::zeros_like(&mlp_out)?;
        }
        rec.mlp_out = dump(&mlp_out)?;
        let post = apply_steer(&mid.broadcast_add(&mlp_out)?, &self.dev, layer, ResidualStream::ResidPost, steering)?;
        rec.resid_post = dump(&post)?;
        Ok(post)
    }

    /// Full forward with hooks. `ablate` optionally zeroes one node
    /// ("attn" or "mlp") in `ablate_layer` — the activation-patching primitive.
    /// `steering` applies per-layer residual interventions (empty = pure base).
    pub fn forward(&self, prompt: &str, ablate_layer: Option<usize>, ablate: Option<&str>, steering: &[Steering]) -> Result<FullTrace> {
        self.forward_ids(&self.tokenize(prompt), ablate_layer, ablate, steering)
            .map(|mut tr| {
                tr.prompt = prompt.to_string();
                tr
            })
    }

    /// Full forward from token ids (works with any tokenizer).
    /// `steering` applies per-layer residual interventions (empty = pure base).
    pub fn forward_ids(
        &self,
        ids: &[u32],
        ablate_layer: Option<usize>,
        ablate: Option<&str>,
        steering: &[Steering],
    ) -> Result<FullTrace> {
        anyhow::ensure!(!ids.is_empty(), "need at least one token");
        anyhow::ensure!(ids.len() <= self.cfg.max_seq, "ids longer than max_seq");
        let t = ids.len();
        let idt = Tensor::from_vec(ids.to_vec(), t, &self.dev)?;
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
            resid = self.block(lw, i, &resid, &mask, &cos, &sin, abl, steering, &mut rec)?;
            layers_out.push(rec);
        }
        let normed = ops::rms_norm(&resid, &self.rms_f, 1e-5)?;
        let logits = normed.matmul(&self.whead)?;
        let logits_dump = dump(&logits)?;
        Ok(FullTrace { prompt: String::new(), layers: layers_out, logits: logits_dump })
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
        steering: &[Steering],
    ) -> Result<(Vec<f32>, Vec<LayerTrace>)> {
        let h = self.cfg.heads;
        let hkv = self.cfg.kv_heads;
        let rep = h / hkv.max(1);
        let hd = self.cfg.dim / h;
        let mut resid = x_tok.clone();
        let mut recs = Vec::new();
        for (i, lw) in self.layers.iter().enumerate() {
            let mut rec = LayerTrace::default();
            resid = apply_steer(&resid, &self.dev, i, ResidualStream::ResidPre, steering)?;
            rec.resid_pre = dump(&resid)?;
            let n1 = ops::rms_norm(&resid, &lw.rms1, 1e-5)?;
            let q = apply_rope(
                &n1.matmul(&lw.wq)?.reshape((1, h, hd))?.transpose(0, 1)?.contiguous()?,
                cos_row,
                sin_row,
                self.cfg.rope_interleaved,
            )?;
            let k = repeat_kv(
                &apply_rope(
                    &n1.matmul(&lw.wk)?.reshape((1, hkv, hd))?.transpose(0, 1)?.contiguous()?,
                    cos_row,
                    sin_row,
                    self.cfg.rope_interleaved,
                )?,
                rep,
            )?;
            let v = repeat_kv(
                &n1.matmul(&lw.wv)?.reshape((1, hkv, hd))?.transpose(0, 1)?.contiguous()?,
                rep,
            )?;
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
            let mid = apply_steer(&resid.broadcast_add(&attn_out)?, &self.dev, i, ResidualStream::ResidMid, steering)?;
            rec.resid_mid = dump(&mid)?;
            let n2 = ops::rms_norm(&mid, &lw.rms2, 1e-5)?;
            // SwiGLU: (silu(x @ Wg) * (x @ Wu)) @ Wd.
            let gate = ops::silu(&n2.matmul(&lw.wg)?)?;
            let up = n2.matmul(&lw.wu)?;
            let mut mlp_out = gate.broadcast_mul(&up)?.matmul(&lw.wd)?;
            if abl == Some("mlp") {
                mlp_out = Tensor::zeros_like(&mlp_out)?;
            }
            rec.mlp_out = dump(&mlp_out)?;
            resid = apply_steer(&mid.broadcast_add(&mlp_out)?, &self.dev, i, ResidualStream::ResidPost, steering)?;
            rec.resid_post = dump(&resid)?;
            recs.push(rec);
        }
        let logits = ops::rms_norm(&resid, &self.rms_f, 1e-5)?.matmul(&self.whead)?;
        let row = logits.flatten_all()?.to_vec1::<f32>()?;
        Ok((row, recs))
    }

    /// Autoregressive generation: prefill the prompt through the cache,
    /// then sample step by step. Returns tokens (prompt + generated).
    /// `steering` applies per-layer residual interventions during every step.
    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
        eos: Option<u32>,
        steering: &[Steering],
    ) -> Result<GenOutput> {
        let ids = self.tokenize(prompt);
        let mut out =
            self.generate_ids(&ids, max_tokens, temperature, top_k, seed, eos, steering)?;
        let bytes: Vec<u8> = out.tokens.iter().map(|&b| b as u8).collect();
        out.text = String::from_utf8_lossy(&bytes).into_owned();
        Ok(out)
    }

    /// Autoregressive generation from token ids (works with any tokenizer).
    /// Returns prompt + generated ids; `text` is left empty for the caller to decode.
    /// `top_k` truncates sampling to the k best tokens (<=0 disables); `temperature`
    /// <= 0 is greedy. Every forward step's hooks are recorded in order.
    pub fn generate_ids(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
        eos: Option<u32>,
        steering: &[Steering],
    ) -> Result<GenOutput> {
        let mut ids = prompt_ids.to_vec();
        let hd = self.cfg.dim / self.cfg.heads;
        let (cos_all, sin_all) = rope_tables(self.cfg.max_seq, hd, self.cfg.rope_theta);
        let cos_t = Tensor::from_vec(cos_all, (self.cfg.max_seq, hd / 2), &self.dev)?;
        let sin_t = Tensor::from_vec(sin_all, (self.cfg.max_seq, hd / 2), &self.dev)?;
        let mut caches: Vec<KvCache> =
            (0..self.cfg.layers).map(|_| KvCache::new(1, self.cfg.max_seq)).collect();
        let mut trace = Vec::new();
        // Prefill through the cache (same code path as decoding).
        let mut last: Vec<f32> = vec![0.0; self.cfg.vocab];
        for pos in 0..ids.len() {
            let idt = Tensor::from_vec(vec![ids[pos]], 1, &self.dev)?;
            let x = self.tok_emb.index_select(&idt, 0)?.to_dtype(DType::F32)?;
            let (row, recs) = self.step(
                &x,
                &cos_t.narrow(0, pos, 1)?,
                &sin_t.narrow(0, pos, 1)?,
                &mut caches,
                None,
                None,
                steering,
            )?;
            trace.push(StepTrace {
                pos,
                token: ids[pos],
                layers: recs,
                logits: Mat { shape: vec![self.cfg.vocab], data: row.clone() },
            });
            last = row;
        }
        let mut rng = Rng(seed);
        let mut gen = 0usize;
        for _ in 0..max_tokens {
            if ids.len() >= self.cfg.max_seq {
                break;
            }
            let tok = sample(&last, temperature, top_k, &mut rng);
            ids.push(tok);
            gen += 1;
            if eos == Some(tok) {
                break;
            }
            let pos = ids.len() - 1;
            let idt = Tensor::from_vec(vec![tok], 1, &self.dev)?;
            let x = self.tok_emb.index_select(&idt, 0)?.to_dtype(DType::F32)?;
            let (row, recs) = self.step(
                &x,
                &cos_t.narrow(0, pos, 1)?,
                &sin_t.narrow(0, pos, 1)?,
                &mut caches,
                None,
                None,
                steering,
            )?;
            trace.push(StepTrace {
                pos,
                token: tok,
                layers: recs,
                logits: Mat { shape: vec![self.cfg.vocab], data: row.clone() },
            });
            last = row;
        }
        Ok(GenOutput { text: String::new(), tokens: ids, steps: gen, trace })
    }

    /// Load Llama-family weights from a name -> (shape, flat f32) map.
    /// HF linear weights are (out, in); they are transposed to our (in, out)
    /// matmul convention on load. Embedding rows are used as-is.
    /// Accepts HF (`model.layers.0.self_attn.q_proj.weight`) or GGUF
    /// (`blk.0.attn_q.weight`) names — candle presents both in the same
    /// (out, in) order, so only the names differ.
    pub fn from_llama_map(
        w: &HashMap<String, (Vec<usize>, Vec<f32>)>,
        cfg: TraceConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let dev = Device::Cpu;
        let hd = cfg.dim / cfg.heads;
        let get = |hf: &str, gguf: &str| -> Result<&(Vec<usize>, Vec<f32>)> {
            w.get(hf).or_else(|| w.get(gguf)).with_context(|| {
                format!("missing tensor '{hf}' (or GGUF alias '{gguf}')")
            })
        };
        // (rows, cols) in HF/GGUF order -> (cols, rows) candle tensor.
        let mat2 = |names: &(String, String), rows: usize, cols: usize| -> Result<Tensor> {
            let (shape, data) = get(&names.0, &names.1)?;
            anyhow::ensure!(
                *shape == vec![rows, cols],
                "{}.{}: expected shape [{rows},{cols}], got {shape:?}",
                names.0,
                names.1
            );
            Tensor::from_vec(transpose_flat(data, rows, cols), (cols, rows), &dev)
                .map_err(anyhow::Error::from)
        };
        let vec1names = |names: &(String, String), n: usize| -> Result<Tensor> {
            let (shape, data) = get(&names.0, &names.1)?;
            anyhow::ensure!(*shape == vec![n], "{}.{}: expected shape [{n}], got {shape:?}", names.0, names.1);
            Tensor::from_vec(data.clone(), n, &dev).map_err(anyhow::Error::from)
        };
        let (emb_shape, emb_data) = get("model.embed_tokens.weight", "token_embd.weight")?;
        anyhow::ensure!(
            *emb_shape == vec![cfg.vocab, cfg.dim],
            "embed_tokens: expected [{},{}], got {emb_shape:?}",
            cfg.vocab,
            cfg.dim
        );
        let tok_emb = Tensor::from_vec(emb_data.clone(), (cfg.vocab, cfg.dim), &dev)?;
        let mut layers = Vec::new();
        for i in 0..cfg.layers {
            let hfp = format!("model.layers.{i}");
            let gfp = format!("blk.{i}");
            let qn = |s: &str| match s {
                "q" => (format!("{hfp}.self_attn.q_proj.weight"), format!("{gfp}.attn_q.weight")),
                "k" => (format!("{hfp}.self_attn.k_proj.weight"), format!("{gfp}.attn_k.weight")),
                "v" => (format!("{hfp}.self_attn.v_proj.weight"), format!("{gfp}.attn_v.weight")),
                "o" => (format!("{hfp}.self_attn.o_proj.weight"), format!("{gfp}.attn_output.weight")),
                "g" => (format!("{hfp}.mlp.gate_proj.weight"), format!("{gfp}.ffn_gate.weight")),
                "u" => (format!("{hfp}.mlp.up_proj.weight"), format!("{gfp}.ffn_up.weight")),
                "d" => (format!("{hfp}.mlp.down_proj.weight"), format!("{gfp}.ffn_down.weight")),
                "n1" => (format!("{hfp}.input_layernorm.weight"), format!("{gfp}.attn_norm.weight")),
                "n2" => (format!("{hfp}.post_attention_layernorm.weight"), format!("{gfp}.ffn_norm.weight")),
                _ => unreachable!(),
            };
            let (qh, kh) = (qn("q"), qn("k"));
            let (vh, oh) = (qn("v"), qn("o"));
            let (gh, uh) = (qn("g"), qn("u"));
            let (dh, n1h) = (qn("d"), qn("n1"));
            let n2h = qn("n2");
            layers.push(LayerWeights {
                wq: mat2(&qh, cfg.heads * hd, cfg.dim)?,
                wk: mat2(&kh, cfg.kv_heads * hd, cfg.dim)?,
                wv: mat2(&vh, cfg.kv_heads * hd, cfg.dim)?,
                wo: mat2(&oh, cfg.dim, cfg.heads * hd)?,
                wg: mat2(&gh, cfg.ff, cfg.dim)?,
                wu: mat2(&uh, cfg.ff, cfg.dim)?,
                wd: mat2(&dh, cfg.dim, cfg.ff)?,
                rms1: vec1names(&n1h, cfg.dim)?,
                rms2: vec1names(&n2h, cfg.dim)?,
            });
        }
        let rms_f = vec1names(
            &("model.norm.weight".to_string(), "output_norm.weight".to_string()),
            cfg.dim,
        )?;
        let whead = if cfg.tie_embeddings {
            tok_emb.transpose(0, 1)?.contiguous()?
        } else {
            let (shape, data) = get("lm_head.weight", "output.weight")?;
            anyhow::ensure!(
                *shape == vec![cfg.vocab, cfg.dim],
                "lm_head: expected [{},{}], got {shape:?}",
                cfg.vocab,
                cfg.dim
            );
            Tensor::from_vec(transpose_flat(data, cfg.vocab, cfg.dim), (cfg.dim, cfg.vocab), &dev)
                .map_err(anyhow::Error::from)?
        };
        Ok(Self { cfg, dev, tok_emb, layers, rms_f, whead })
    }

    /// Negative log-likelihood of `ids[1..]` given each prefix (teacher forcing).
/// Returns (total_nll, predicted_count). Powers the perplexity eval gate.
/// `steering` applies during scoring too, so patched-model NLL reflects steering.
    pub fn nll(&self, ids: &[u32], steering: &[Steering]) -> Result<(f64, usize)> {
        anyhow::ensure!(ids.len() >= 2, "need at least 2 tokens for NLL");
        anyhow::ensure!(ids.len() <= self.cfg.max_seq, "ids longer than max_seq");
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= self.cfg.vocab) {
            anyhow::bail!("token id {bad} out of vocab {}", self.cfg.vocab);
        }
        let hd = self.cfg.dim / self.cfg.heads;
        let (cos_all, sin_all) = rope_tables(self.cfg.max_seq, hd, self.cfg.rope_theta);
        let cos_t = Tensor::from_vec(cos_all, (self.cfg.max_seq, hd / 2), &self.dev)?;
        let sin_t = Tensor::from_vec(sin_all, (self.cfg.max_seq, hd / 2), &self.dev)?;
        let mut caches: Vec<KvCache> =
            (0..self.cfg.layers).map(|_| KvCache::new(1, self.cfg.max_seq)).collect();
        let mut total = 0.0f64;
        for pos in 0..ids.len() - 1 {
            let idt = Tensor::from_vec(vec![ids[pos]], 1, &self.dev)?;
            let x = self.tok_emb.index_select(&idt, 0)?.to_dtype(DType::F32)?;
            let (row, _) = self.step(
                &x,
                &cos_t.narrow(0, pos, 1)?,
                &sin_t.narrow(0, pos, 1)?,
                &mut caches,
                None,
                None,
                steering,
            )?;
            let max = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum = 0.0f64;
            for &l in &row {
                sum += ((l - max) as f64).exp();
            }
            let lp = (row[ids[pos + 1] as usize] - max) as f64 - sum.ln();
            total -= lp;
        }
        Ok((total, ids.len() - 1))
    }

    /// Last-token residual stream of one layer — the LAT readout.
    /// Captures always run unsteered (steering is the intervention, not the measurement).
    pub fn last_token(&self, prompt: &str, layer: usize, key: &str) -> Result<Vec<f32>> {
        let tr = self.forward(prompt, None, None, &[])?;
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
        let tr = self.forward(prompt, None, None, &[])?;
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

/// Add all matching steering deltas (`alpha * vector`, residual dim) to `x`.
/// `x` is `(t, dim)`; the delta broadcasts over rows.
fn apply_steer(
    x: &Tensor,
    dev: &Device,
    layer: usize,
    stream: weightsmithy_core::Stream,
    steering: &[weightsmithy_core::Steering],
) -> Result<Tensor> {
    let mut y = x.clone();
    for s in steering.iter().filter(|s| s.layer == layer && s.stream == stream) {
        anyhow::ensure!(
            s.vector.len() == x.dim(x.rank() - 1)?,
            "steer vector dim {} != stream dim {}",
            s.vector.len(),
            x.dim(x.rank() - 1)?
        );
        let d: Vec<f32> = s.vector.iter().map(|v| v * s.alpha).collect();
        let dt = Tensor::from_vec(d, (1, s.vector.len()), dev)?;
        y = y.broadcast_add(&dt)?;
    }
    Ok(y)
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
    /// Per-step hooks in order (prefill steps first, then decoded steps).
    pub trace: Vec<StepTrace>,
}

/// One decoded/prefill step's hooks: per-layer records plus the logits row
/// that the next token was sampled from.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StepTrace {
    pub pos: usize,
    pub token: u32,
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

/// Efficient sweep: one forward per prompt, sliced per layer.
/// Same output as `build_all_layers` with 2N forwards instead of 2N*L.
pub fn build_sweep(
    concept: &str,
    stream: &str,
    seed: u64,
    model: &TinyTransformer,
    pairs: &[(String, String)],
) -> Result<HashMap<usize, weightsmithy_analyze::repe::ContrastCapture>> {
    use weightsmithy_analyze::repe::{ContrastCapture, ContrastPair};
    anyhow::ensure!(!pairs.is_empty(), "need at least one pair");
    let layers = model.config().layers;
    let dim = model.config().dim;
    // Trace each prompt once.
    let mut plus_traces = Vec::new();
    let mut minus_traces = Vec::new();
    for (plus, minus) in pairs {
        plus_traces.push(model.forward(plus, None, None, &[])?);
        minus_traces.push(model.forward(minus, None, None, &[])?);
    }
    let last_row = |tr: &FullTrace, layer: usize| -> Result<Vec<f32>> {
        let rec = tr.layers.get(layer).with_context(|| format!("no layer {layer}"))?;
        let seq = match stream {
            "resid_pre" => &rec.resid_pre,
            "attn_out" => &rec.attn_out,
            "resid_mid" => &rec.resid_mid,
            "mlp_out" => &rec.mlp_out,
            "resid_post" => &rec.resid_post,
            _ => anyhow::bail!("unknown stream key '{stream}'"),
        };
        let t = seq.shape[0];
        Ok(seq.data[(t - 1) * dim..].to_vec())
    };
    let mut map = HashMap::new();
    for l in 0..layers {
        let mut out = Vec::new();
        for (i, (pt, mt)) in plus_traces.iter().zip(minus_traces.iter()).enumerate() {
            out.push(ContrastPair {
                id: format!("pair{i}"),
                plus: last_row(pt, l)?,
                minus: last_row(mt, l)?,
            });
        }
        let cap = ContrastCapture {
            concept: concept.to_string(),
            activation_key: format!("blocks.{l}.{stream}"),
            dim,
            seed,
            pairs: out,
        };
        cap.validate()?;
        map.insert(l, cap);
    }
    Ok(map)
}

/// Same as `build_capture` but from pre-tokenized id pairs (real tokenizers).
pub fn build_capture_ids(
    concept: &str,
    layer: usize,
    stream: &str,
    seed: u64,
    model: &TinyTransformer,
    pairs: &[(Vec<u32>, Vec<u32>)],
) -> Result<weightsmithy_analyze::repe::ContrastCapture> {
    use weightsmithy_analyze::repe::{ContrastCapture, ContrastPair};
    let dim = model.config().dim;
    let mut out = Vec::new();
    for (i, (plus, minus)) in pairs.iter().enumerate() {
        let pt = model.forward_ids(plus, None, None, &[])?;
        let mt = model.forward_ids(minus, None, None, &[])?;
        let row = |tr: &FullTrace| -> Result<Vec<f32>> {
            let rec = tr.layers.get(layer).with_context(|| format!("no layer {layer}"))?;
            let seq = match stream {
                "resid_pre" => &rec.resid_pre,
                "attn_out" => &rec.attn_out,
                "resid_mid" => &rec.resid_mid,
                "mlp_out" => &rec.mlp_out,
                "resid_post" => &rec.resid_post,
                _ => anyhow::bail!("unknown stream key '{stream}'"),
            };
            let t = seq.shape[0];
            Ok(seq.data[(t - 1) * dim..].to_vec())
        };
        out.push(ContrastPair { id: format!("pair{i}"), plus: row(&pt)?, minus: row(&mt)? });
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

/// Sweep over id pairs (real-tokenizer analogue of `build_sweep`).
pub fn build_sweep_ids(
    concept: &str,
    stream: &str,
    seed: u64,
    model: &TinyTransformer,
    pairs: &[(Vec<u32>, Vec<u32>)],
) -> Result<HashMap<usize, weightsmithy_analyze::repe::ContrastCapture>> {
    let mut map = HashMap::new();
    for l in 0..model.config().layers {
        map.insert(l, build_capture_ids(concept, l, stream, seed, model, pairs)?);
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
        let a = m.forward("hello leaves", None, None, &[]).unwrap();
        let b = m.forward("hello leaves", None, None, &[]).unwrap();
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
        let base = m.forward("hello leaves", None, None, &[]).unwrap();
        let cut = m.forward("hello leaves", Some(1), Some("mlp"), &[]).unwrap();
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
    fn rope_matches_hand_rotation() {        use candle_core::{DType, Device, Tensor};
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
        let full = m.forward("hello leaves", None, None, &[]).unwrap();
        let t = 12; // len("hello leaves")
        let v = 256;
        let full_last = &full.logits.data[(t - 1) * v..];
        // Reproduce prefill stepwise via generate with max_tokens 0.
        let gen = m.generate("hello leaves", 0, 0.0, 0, 7, None, &[]).unwrap();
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
        let gen1 = m.generate("hello leaves", 1, 0.0, 0, 7, None, &[]).unwrap();
        assert_eq!(gen1.tokens[t], best as u32);
    }

    #[test]
    fn generate_is_deterministic_and_stops() {
        let m = tiny();
        let a = m.generate("abc", 8, 0.0, 0, 99, None, &[]).unwrap();
        let b = m.generate("abc", 8, 0.0, 0, 99, None, &[]).unwrap();
        assert_eq!(a, b);
        assert!(a.steps <= 8);
        // EOS stop: feed a byte we force as EOS after 1 step is enough to check plumbing.
        let eos_tok = a.tokens[3];
        let c = m.generate("abc", 8, 0.0, 0, 99, Some(eos_tok), &[]).unwrap();
        assert!(c.steps <= a.steps);
    }

    #[test]
    fn top_k_one_equals_greedy() {
        let m = tiny();
        let g = m.generate("hello leaves", 4, 0.0, 0, 7, None, &[]).unwrap();
        let k = m.generate("hello leaves", 4, 1.0, 1, 7, None, &[]).unwrap();
        assert_eq!(g.tokens, k.tokens);
    }

    #[test]
    fn per_step_trace_covers_every_position() {
        let m = tiny();
        // "ab" -> 2 prompt tokens + up to 3 decoded = 5 traced steps.
        let out = m.generate("ab", 3, 0.0, 0, 11, None, &[]).unwrap();
        assert_eq!(out.trace.len(), out.tokens.len());
        for (i, st) in out.trace.iter().enumerate() {
            assert_eq!(st.pos, i);
            assert_eq!(st.token, out.tokens[i]);
            assert_eq!(st.layers.len(), 2);
            assert_eq!(st.logits.shape, vec![256]);
            assert_eq!(st.logits.data.len(), 256);
            assert!(st.layers.iter().all(|l| l.resid_post.data.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn steering_adds_exact_delta_to_stream() {
        use weightsmithy_core::{Steering, Stream};
        let m = tiny();
        // resid_post of layer 1, last token, with and without steering.
        let base = m.last_token("hello leaves", 1, "resid_post").unwrap();
        let st = Steering {
            layer: 1,
            stream: Stream::ResidPost,
            vector: vec![1.0; 16],
            alpha: 0.5,
        };
        let tr = m.forward("hello leaves", None, None, &[st]).unwrap();
        let got = &tr.layers[1].resid_post.data[11 * 16..];
        assert_eq!(got.len(), 16);
        for (g, b) in got.iter().zip(base.iter()) {
            assert!((g - (b + 0.5)).abs() < 1e-4, "got {g}, want {}", b + 0.5);
        }
        // Other layers untouched by a layer-1 steer.
        let l0 = &tr.layers[0].resid_post.data[11 * 16..];
        let base0 = m.forward("hello leaves", None, None, &[]).unwrap().layers[0].resid_post.data[11 * 16..].to_vec();
        assert_eq!(l0, &base0[..]);
    }

    #[test]
    fn steering_changes_generation_deterministically() {
        use weightsmithy_core::{Steering, Stream};
        let m = tiny();
        let a = m.generate("hello leaves", 4, 0.0, 0, 7, None, &[]).unwrap();
        let st = || vec![Steering {
            layer: 1,
            stream: Stream::ResidPost,
            vector: vec![2.0; 16],
            alpha: 1.0,
        }];
        let b = m.generate("hello leaves", 4, 0.0, 0, 7, None, &st()).unwrap();
        let c = m.generate("hello leaves", 4, 0.0, 0, 7, None, &st()).unwrap();
        assert_ne!(a.tokens, b.tokens, "steering must change generation");
        assert_eq!(b.tokens, c.tokens, "steering must be deterministic");
        assert_eq!(b.trace.len(), b.tokens.len());
    }

    #[test]
    fn steering_rejects_bad_stream_and_dim() {
        use weightsmithy_core::{Steering, Stream};
        let m = tiny();
        // Wrong dim for a dim-16 stream.
        let bad = vec![Steering { layer: 0, stream: Stream::ResidPost, vector: vec![1.0; 4], alpha: 1.0 }];
        assert!(m.forward("hi", None, None, &bad).is_err());
        // Unknown stream names fail at parse, not silently ignored.
        assert!("attn_out".parse::<Stream>().is_err());
        assert_eq!("resid_mid".parse::<Stream>().unwrap(), Stream::ResidMid);
    }

    #[test]
    fn halves_rope_matches_neo_x_convention() {
        use candle_core::{Device, Tensor};
        // head_dim 4, position 1: y = [x0*cos1 - x2*sin1, x1*cos01 - x3*sin01,
        //                               x0*sin1 + x2*cos1, x1*sin01 + x3*cos01].
        let (cos_all, sin_all) = rope_tables(4, 4, 10000.0);
        let dev = Device::Cpu;
        let cos = Tensor::from_vec(cos_all, (4, 2), &dev).unwrap();
        let sin = Tensor::from_vec(sin_all, (4, 2), &dev).unwrap();
        let x = Tensor::from_vec(vec![1.0f32, 0.0, 1.0, 0.0], (1, 1, 1, 4), &dev).unwrap();
        let y = rotary_emb::rope(
            &x,
            &cos.narrow(0, 1, 1).unwrap(),
            &sin.narrow(0, 1, 1).unwrap(),
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        let (c1, s1, c01, s01) = (1.0f32.cos(), 1.0f32.sin(), 0.01f32.cos(), 0.01f32.sin());
        assert!((y[0] - (c1 - s1)).abs() < 1e-5, "got {y:?}");
        assert!((y[1] - (0.0 * c01 - 0.0 * s01)).abs() < 1e-5, "got {y:?}");
        assert!((y[2] - (s1 + c1)).abs() < 1e-5, "got {y:?}");
        assert!((y[3] - 0.0).abs() < 1e-5, "got {y:?}");
    }

    #[test]
    fn repeat_kv_interleaves_in_order() {
        use candle_core::{Device, Tensor};
        let dev = Device::Cpu;
        // (h_kv=1, t=1, hd=2) value [a,b], repeated x2 -> rows [a,b],[a,b].
        let x = Tensor::from_vec(vec![3.0f32, 4.0], (1, 1, 2), &dev).unwrap();
        let y = repeat_kv(&x, 2).unwrap();
        assert_eq!(y.dims(), &[2, 1, 2]);
        assert_eq!(y.flatten_all().unwrap().to_vec1::<f32>().unwrap(), vec![3.0, 4.0, 3.0, 4.0]);
        // n_rep 1 is identity.
        let z = repeat_kv(&x, 1).unwrap();
        assert_eq!(z.flatten_all().unwrap().to_vec1::<f32>().unwrap(), vec![3.0, 4.0]);
    }

    #[test]
    fn nll_is_finite_and_counts() {
        let m = tiny();
        let (nll, n) = m.nll(&[1, 2, 3], &[]).unwrap();
        assert_eq!(n, 2);
        assert!(nll.is_finite() && nll >= 0.0);
        assert!(m.nll(&[1], &[]).is_err());
    }

    #[test]
    fn sweep_matches_layer_by_layer() {
        let m = tiny();
        let pairs = vec![("ab".to_string(), "cd".to_string()), ("ef".to_string(), "gh".to_string())];
        let a = build_all_layers("t", "resid_post", 1, &m, &pairs).unwrap();
        let b = build_sweep("t", "resid_post", 1, &m, &pairs).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn transpose_flat_swaps_axes() {        // [[1,2,3],[4,5,6]] (2x3) -> [[1,4],[2,5],[3,6]] (3x2).
        assert_eq!(
            transpose_flat(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn smollm2_config_parses() {
        let json = r#"{"hidden_size":576,"intermediate_size":1536,"num_attention_heads":9,
            "num_hidden_layers":30,"num_key_value_heads":3,"rms_norm_eps":1e-05,
            "rope_theta":100000.0,"vocab_size":49152,"rope_interleaved":false,
            "tie_word_embeddings":true}"#;
        let c = LlamaHfConfig::from_json(json).unwrap();
        assert!(!c.rope_interleaved);
        assert!(c.tie_word_embeddings);
        let t = c.to_trace_config(64);
        assert_eq!((t.dim, t.heads, t.kv_heads, t.layers, t.ff), (576, 9, 3, 30, 1536));
        assert_eq!(t.head_dim(), 64);
    }

    #[test]
    fn llama_mapping_loads_synthetic_hf_names() {
        use std::collections::HashMap;
        // Tiny Llama-shaped map with real HF names; verifies the transpose
        // convention and shape asserts without the 269 MB download.
        let (dim, heads, kh, ff, vocab) = (8, 4, 2, 16, 32);
        let hd = dim / heads;
        let mut w: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let eye = |r: usize, c: usize| -> (Vec<usize>, Vec<f32>) {
            let mut m = vec![0.0f32; r * c];
            for i in 0..r.min(c) {
                m[i * c + i] = 1.0;
            }
            (vec![r, c], m)
        };
        w.insert("model.embed_tokens.weight".into(), eye(vocab, dim));
        for i in 0..1 {
            let p = format!("model.layers.{i}");
            w.insert(format!("{p}.self_attn.q_proj.weight"), eye(heads * hd, dim));
            w.insert(format!("{p}.self_attn.k_proj.weight"), eye(kh * hd, dim));
            w.insert(format!("{p}.self_attn.v_proj.weight"), eye(kh * hd, dim));
            w.insert(format!("{p}.self_attn.o_proj.weight"), eye(dim, heads * hd));
            w.insert(format!("{p}.mlp.gate_proj.weight"), eye(ff, dim));
            w.insert(format!("{p}.mlp.up_proj.weight"), eye(ff, dim));
            w.insert(format!("{p}.mlp.down_proj.weight"), eye(dim, ff));
            w.insert(format!("{p}.input_layernorm.weight"), (vec![dim], vec![1.0; dim]));
            w.insert(format!("{p}.post_attention_layernorm.weight"), (vec![dim], vec![1.0; dim]));
        }
        w.insert("model.norm.weight".into(), (vec![dim], vec![1.0; dim]));
        let cfg = TraceConfig {
            vocab, dim, heads, kv_heads: kh, layers: 1, ff,
            max_seq: 16, seed: 0, rope_theta: 10000.0,
            rope_interleaved: false, tie_embeddings: true,
        };
        let m = TinyTransformer::from_llama_map(&w, cfg).unwrap();
        // Identity-ish weights: last-token stream must be finite and deterministic.
        // (Prompt uses low bytes: synthetic vocab is only 32.)
        let a = m.last_token("\x05\x06", 0, "resid_post").unwrap();
        let b = m.last_token("\x05\x06", 0, "resid_post").unwrap();
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));
        // Wrong tensor name must fail loudly, not silently zero-fill.
        let mut bad = w.clone();
        bad.remove("model.layers.0.mlp.gate_proj.weight");
        assert!(TinyTransformer::from_llama_map(&bad, cfg).is_err());
    }

    #[test]
    fn llama_mapping_accepts_gguf_names() {
        use std::collections::HashMap;
        // Same tiny map, GGUF naming — proves a GGUF file loads into the
        // identical model as its safetensors twin (parity precondition).
        let (dim, heads, kh, ff, vocab) = (8, 4, 2, 16, 32);
        let hd = dim / heads;
        let mut w: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let eye = |r: usize, c: usize| -> (Vec<usize>, Vec<f32>) {
            let mut m = vec![0.0f32; r * c];
            for i in 0..r.min(c) {
                m[i * c + i] = 1.0;
            }
            (vec![r, c], m)
        };
        w.insert("token_embd.weight".into(), eye(vocab, dim));
        for i in 0..1 {
            let p = format!("blk.{i}");
            w.insert(format!("{p}.attn_q.weight"), eye(heads * hd, dim));
            w.insert(format!("{p}.attn_k.weight"), eye(kh * hd, dim));
            w.insert(format!("{p}.attn_v.weight"), eye(kh * hd, dim));
            w.insert(format!("{p}.attn_output.weight"), eye(dim, heads * hd));
            w.insert(format!("{p}.ffn_gate.weight"), eye(ff, dim));
            w.insert(format!("{p}.ffn_up.weight"), eye(ff, dim));
            w.insert(format!("{p}.ffn_down.weight"), eye(dim, ff));
            w.insert(format!("{p}.attn_norm.weight"), (vec![dim], vec![1.0; dim]));
            w.insert(format!("{p}.ffn_norm.weight"), (vec![dim], vec![1.0; dim]));
        }
        w.insert("output_norm.weight".into(), (vec![dim], vec![1.0; dim]));
        let cfg = TraceConfig {
            vocab, dim, heads, kv_heads: kh, layers: 1, ff,
            max_seq: 16, seed: 0, rope_theta: 10000.0,
            rope_interleaved: false, tie_embeddings: true,
        };
        let m = TinyTransformer::from_llama_map(&w, cfg).unwrap();
        let a = m.last_token("\x05\x06", 0, "resid_post").unwrap();
        assert!(a.iter().all(|v| v.is_finite()));
        // Identical weights under HF names must trace identically (order-proof).
        let mut whf: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let ren = [
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
            ("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight"),
            ("blk.0.attn_v.weight", "model.layers.0.self_attn.v_proj.weight"),
            ("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight"),
            ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight"),
            ("blk.0.ffn_up.weight", "model.layers.0.mlp.up_proj.weight"),
            ("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"),
            ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
            ("blk.0.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight"),
            ("output_norm.weight", "model.norm.weight"),
        ];
        for (g, h) in ren {
            whf.insert(h.to_string(), w[g].clone());
        }
        let m2 = TinyTransformer::from_llama_map(&whf, cfg).unwrap();
        let b = m2.last_token("\x05\x06", 0, "resid_post").unwrap();
        assert_eq!(a, b);
    }
}
